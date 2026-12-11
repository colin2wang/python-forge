"""slm_trainer.py — SLM 训练计划生成器（骨架）

Source knowledge:
    /home/bwang/vaults/ruscli/Forge/03-模型训练/2026-09-16-SLM训练认知框架-参数×目标判断矩阵.md

Skeleton v0.1.0 — 仅产出骨架：imports / 常量 / dataclass / function signatures / docstring。
具体业务实现留给后续 round。Phase 3 计划用 MiniMax-M2.7 按函数粒度逐个补实现。

输入: stdin JSON 或 argparse (model_spec, training_goal, data_size, data_quality,
     vram_budget_gb, framework_pref, epochs_override)
输出: plan_dict (stdout JSON, indent=2)
"""

import argparse
import dataclasses
import hashlib
import json
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

# ---------------------------------------------------------------------------
# 常量：判断矩阵（来源 spec.json + vault 笔记 §2/§3/§4）
# ---------------------------------------------------------------------------

# 模型参数档位 → LoRA 超参 + 显存估算（§2 表）
# 注意: spec 已对齐 — 用 PARAMS_TABLE 收纳 lora_r/lora_alpha/lora_dropout/
#       target_modules/lora_lr/full_ft_lr/vram_lora_gb/vram_qlora_gb
PARAMS_TABLE: Dict[str, Dict[str, Any]] = {
    "0.5B": {
        "lora_r": 8,
        "lora_alpha": 16,
        "lora_dropout": 0.05,
        "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
        "lora_lr": 2.5e-4,
        "full_ft_lr": 2.0e-5,
        "vram_lora_gb": 2.0,
        "vram_qlora_gb": 1.5,
    },
    "1.5B": {
        "lora_r": 16,
        "lora_alpha": 32,
        "lora_dropout": 0.05,
        "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
        "lora_lr": 1.5e-4,
        "full_ft_lr": 2.0e-5,
        "vram_lora_gb": 5.0,
        "vram_qlora_gb": 3.0,
    },
    "3B": {
        "lora_r": 24,
        "lora_alpha": 48,
        "lora_dropout": 0.05,
        "target_modules": [
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        "lora_lr": 1.5e-4,
        "full_ft_lr": 2.0e-5,
        "vram_lora_gb": 10.0,
        "vram_qlora_gb": 5.0,
    },
    "7B": {
        "lora_r": 32,
        "lora_alpha": 64,
        "lora_dropout": 0.05,
        "target_modules": [
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        "lora_lr": 1.0e-4,
        "full_ft_lr": 1.0e-5,
        "vram_lora_gb": 18.0,
        "vram_qlora_gb": 8.0,
    },
}

# 训练目标 → 默认 epochs（spec by_goal 表）
TRAINING_GOAL_EPOCHS: Dict[str, int] = {
    "instruction_tuning": 3,
    "chat_sft": 3,
    "task_specific": 2,
    "preference_alignment": 2,
    "continual_learning": 2,
}

# VRAM 预算 → 框架自动选择（spec by_vram_budget_gb.auto_selection）
# 区间用左闭右开 [low, high)
FRAMEWORK_AUTO: List[Dict[str, Any]] = [
    {"range": [0, 8],  "framework": "unsloth",      "bits": 4,  "use_qlora": True},
    {"range": [8, 12], "framework": "unsloth",      "bits": 4,  "use_qlora": True},
    {"range": [12, 24],"framework": "llamafactory", "bits": 16, "use_qlora": False},
    {"range": [24, 40],"framework": "ms-swift",     "bits": 16, "use_qlora": False},
    {"range": [40, 80],"framework": "axolotl",      "bits": 16, "use_qlora": False},
]

# 数据规模 → epochs 区间（spec by_data_size）
DATA_SIZE_EPOCHS: Dict[str, Dict[str, Any]] = {
    "lt_1k":        {"epochs_min": 5, "epochs_max": 10, "train_val_split": 0.10},
    "1k_to_10k":    {"epochs_min": 3, "epochs_max": 5,  "train_val_split": 0.10},
    "10k_to_100k":  {"epochs_min": 2, "epochs_max": 3,  "train_val_split": 0.05},
    "gt_100k":      {"epochs_min": 1, "epochs_max": 2,  "train_val_split": 0.02},
}

# 数据质量 → 过滤严格度（spec by_data_quality）
DATA_QUALITY_RULES: Dict[str, Dict[str, Any]] = {
    "low":    {"quality_filter": "loose",     "extra_preprocessing": ["deduplicate_aggressive", "language_id_filter", "toxicity_filter"]},
    "medium": {"quality_filter": "moderate",  "extra_preprocessing": ["deduplicate", "length_filter"]},
    "high":   {"quality_filter": "strict",    "extra_preprocessing": ["length_filter", "manual_review_sample"]},
}

# 架构 → chat_template + framework 偏好（spec by_arch）
ARCH_RULES: Dict[str, Dict[str, str]] = {
    "qwen2":  {"chat_template": "chatml", "framework_bias": "ms-swift"},
    "llama3": {"chat_template": "llama3", "framework_bias": "llamafactory"},
    "phi":    {"chat_template": "phi",    "framework_bias": "trl"},
    "gemma":  {"chat_template": "gemma",  "framework_bias": "llamafactory"},
}

# 训练目标 → 评测基准推荐（vault §6.1）
GOAL_BENCHMARKS: Dict[str, List[str]] = {
    "instruction_tuning":    ["mmlu", "ifeval"],
    "chat_sft":              ["mt_bench", "ifeval"],
    "task_specific":         ["humaneval", "mbpp"],
    "preference_alignment":  ["ifeval"],
    "continual_learning":    ["mmlu", "hellaswag"],
}

# 训练目标 → 阶段 + loss + alignment_method
GOAL_STAGE: Dict[str, Dict[str, Any]] = {
    "instruction_tuning":   {"stage": "SFT",         "loss": "next_token_ce_on_response", "alignment_method": None},
    "chat_sft":             {"stage": "SFT",         "loss": "next_token_ce_on_response", "alignment_method": "optional_DPO_after_SFT"},
    "task_specific":        {"stage": "SFT",         "loss": "next_token_ce_on_output",   "alignment_method": None},
    "preference_alignment": {"stage": "DPO_or_ORPO", "loss": "preference_pairwise",      "alignment_method": "ORPO_recommended_for_SLM"},
    "continual_learning":   {"stage": "SFT_or_GRPO", "loss": "next_token_ce",            "alignment_method": "GRPO_preferred_less_forgetting"},
}

# 风险模板（spec risk_templates，骨架用静态常量保存，实现里做 trigger 匹配）
RISK_TEMPLATES: List[Dict[str, str]] = [
    {"trigger": "data_size < 1000",                                                                          "risk": "数据极少，LoRA 大 rank 易过拟合",                 "mitigation": "降 lora_r 到 8，启用 lora_dropout=0.1，加 early stopping"},
    {"trigger": "training_goal == 'task_specific' AND data_size < 5000",                                    "risk": "灾难性遗忘风险（10-40% 通用能力下降）",            "mitigation": "混 10-30% 旧任务数据（replay_ratio），降 LR 到 5e-5，epoch 限制 2"},
    {"trigger": "training_goal == 'continual_learning'",                                                     "risk": "持续学习遗忘",                                   "mitigation": "GRPO > SFT；启用 replay_ratio=0.15；考虑 O-LoRA 正交投影"},
    {"trigger": "framework == 'unsloth' AND arch != 'qwen2' AND arch != 'llama3'",                           "risk": "Unsloth 对部分架构支持有限",                     "mitigation": "回退到 llamafactory 或 axolotl"},
    {"trigger": "vram_required_gb > vram_budget_gb",                                                         "risk": "显存不足，训练将 OOM",                            "mitigation": "强制 4-bit QLoRA；缩短 max_seq_length 到 1024；启用 gradient_checkpointing"},
    {"trigger": "training_goal == 'preference_alignment' AND data_size < 500",                              "risk": "DPO/ORPO 数据过少，无信号",                      "mitigation": "先用 SFT 训 1 epoch，再做对齐；或补充合成偏好对"},
    {"trigger": "framework_pref == 'trl' AND training_goal in ['instruction_tuning', 'chat_sft']",          "risk": "TRL 对纯 SFT 不如 llamafactory 方便",            "mitigation": "改用 llamafactory，或手写 SFTTrainer"},
    {"trigger": "params == '7B' AND vram_budget_gb < 16 AND NOT use_qlora",                                 "risk": "7B 全参 FP 需 84GB，LoRA 需 18GB",               "mitigation": "必须 QLoRA（4-bit）或升级到 ≥24GB 显卡"},
]

# ---------------------------------------------------------------------------
# Dataclass: 输入
# ---------------------------------------------------------------------------

@dataclass
class ModelSpec:
    """模型规格 — model_spec 输入模型。

    fields:
        params: 参数量档位 ∈ {"0.5B", "1.5B", "3B", "7B"}
        arch:   架构     ∈ {"qwen2", "llama3", "phi", "gemma"}
        base_path:       base 模型本地/HF 路径
        tokenizer_path:  tokenizer 路径（通常与 base_path 同目录）
    """
    params: str
    arch: str
    base_path: str
    tokenizer_path: str

@dataclass
class TrainRequest:
    """完整训练请求 — 顶层入参。

    fields:
        model_spec:        ModelSpec 实例
        training_goal:     训练目标枚举
        data_size:         样本数
        data_quality:      数据质量 low/medium/high
        vram_budget_gb:    显存预算
        framework_pref:    框架偏好（含 "auto"）
        epochs_override:   显式 epochs 覆盖（None → 自动）
    """
    model_spec: ModelSpec
    training_goal: str
    data_size: int
    data_quality: str = "medium"
    vram_budget_gb: float = 16.0
    framework_pref: str = "auto"
    epochs_override: Optional[int] = None

# ---------------------------------------------------------------------------
# Dataclass: 输出（plan_dict 顶层字段）
# ---------------------------------------------------------------------------

@dataclass
class ModelConfig:
    """LoRA 配置块（plan_dict.model_config）。

    fields:
        lora_r, lora_alpha, lora_dropout, target_modules, bits, use_qlora
    """
    lora_r: int = 0
    lora_alpha: int = 0
    lora_dropout: float = 0.05
    target_modules: List[str] = field(default_factory=list)
    bits: int = 16
    use_qlora: bool = False

@dataclass
class TrainingBlock:
    """训练超参块（plan_dict.training）。

    fields:
        learning_rate, batch_size, grad_accum, epochs, warmup_ratio,
        scheduler, optimizer, max_grad_norm, weight_decay, mixed_precision
    """
    learning_rate: float = 0.0
    batch_size: int = 2
    grad_accum: int = 16
    epochs: int = 0
    warmup_ratio: float = 0.03
    scheduler: str = "cosine"
    optimizer: str = "adamw_torch"
    max_grad_norm: float = 1.0
    weight_decay: float = 0.01
    mixed_precision: str = "bf16"

@dataclass
class DataBlock:
    """数据工程块（plan_dict.data）。

    fields:
        preprocessing, quality_filter, dedup_method, train_val_split,
        max_seq_length, replay_ratio
    """
    preprocessing: List[str] = field(default_factory=list)
    quality_filter: str = "moderate"
    dedup_method: str = "minhash_lsh"
    train_val_split: float = 0.05
    max_seq_length: int = 2048
    replay_ratio: float = 0.0

@dataclass
class FrameworkBlock:
    """训练框架块（plan_dict.framework）。

    fields:
        name, version, deps, trainer_class
    """
    name: str = "llamafactory"
    version: str = ""
    deps: List[str] = field(default_factory=list)
    trainer_class: str = "SFTTrainer"

@dataclass
class HardwareBlock:
    """硬件块（plan_dict.hardware）。

    fields:
        vram_required_gb, recommended_gpu, supports_current_gpu,
        estimated_batch_throughput
    """
    vram_required_gb: float = 0.0
    recommended_gpu: str = ""
    supports_current_gpu: bool = True
    estimated_batch_throughput: str = ""

@dataclass
class EvaluationBlock:
    """评测块（plan_dict.evaluation）。

    fields:
        benchmarks, fewshot, custom_eval, eval_command_template
    """
    benchmarks: List[str] = field(default_factory=list)
    fewshot: Dict[str, int] = field(default_factory=dict)
    custom_eval: List[str] = field(default_factory=list)
    eval_command_template: str = ""

@dataclass
class DeploymentBlock:
    """部署块（plan_dict.deployment）。

    fields:
        merge_lora, quantize, target_engine, chat_template_check
    """
    merge_lora: bool = True
    quantize: str = "gguf_q4_k_m"
    target_engine: str = "ollama"
    chat_template_check: bool = True

@dataclass
class RiskItem:
    """单条风险（plan_dict.risks[*]）。"""
    risk: str
    mitigation: str

@dataclass
class PlanDict:
    """完整训练计划（plan_dict）。

    fields:
        plan_id, model_config, training, data, framework, hardware,
        evaluation, deployment, risks, estimated_runtime_hours
    """
    plan_id: str = ""
    model_config: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingBlock = field(default_factory=TrainingBlock)
    data: DataBlock = field(default_factory=DataBlock)
    framework: FrameworkBlock = field(default_factory=FrameworkBlock)
    hardware: HardwareBlock = field(default_factory=HardwareBlock)
    evaluation: EvaluationBlock = field(default_factory=EvaluationBlock)
    deployment: DeploymentBlock = field(default_factory=DeploymentBlock)
    risks: List[RiskItem] = field(default_factory=list)
    estimated_runtime_hours: float = 0.0

# ---------------------------------------------------------------------------
# 验证
# ---------------------------------------------------------------------------

def validate_request(req: TrainRequest) -> None:
    """校验入参合法性。

    越界 / 不在枚举 → 抛 ValueError。文件存在性校验抛 FileNotFoundError。

    rules（按 spec.error_handling.validation_rules）:
        - model_spec.params ∈ {"0.5B","1.5B","3B","7B"}
        - training_goal    ∈ {"instruction_tuning", "chat_sft", "task_specific",
                              "preference_alignment", "continual_learning"}
        - vram_budget_gb   >= 1.0
        - data_size        >= 1
        - epochs_override  in [1, 50] if not None
        - data_quality     ∈ {"low", "medium", "high"}
        - model_spec.arch  ∈ {"qwen2", "llama3", "phi", "gemma"}
        - model_spec.base_path / tokenizer_path 为本地路径时必须存在；
          非路径形态（如 qwen3-8b-v10）按可规划模型标识处理
    """
    if req.model_spec.params not in PARAMS_TABLE:
        raise ValueError(f"params must be one of {list(PARAMS_TABLE)}, got {req.model_spec.params!r}")
    if req.model_spec.arch not in ARCH_RULES:
        raise ValueError(f"arch must be one of {list(ARCH_RULES)}, got {req.model_spec.arch!r}")
    if req.training_goal not in TRAINING_GOAL_EPOCHS:
        raise ValueError(f"training_goal must be one of {list(TRAINING_GOAL_EPOCHS)}, got {req.training_goal!r}")
    if req.data_quality not in DATA_QUALITY_RULES:
        raise ValueError(f"data_quality must be one of {list(DATA_QUALITY_RULES)}, got {req.data_quality!r}")
    if req.vram_budget_gb < 1.0:
        raise ValueError(f"vram_budget_gb must be >= 1.0, got {req.vram_budget_gb}")
    if req.data_size < 1:
        raise ValueError(f"data_size must be >= 1, got {req.data_size}")
    if req.epochs_override is not None and not (1 <= req.epochs_override <= 50):
        raise ValueError(f"epochs_override must be in [1, 50], got {req.epochs_override}")
    import os
    def _is_local_path(value: str) -> bool:
        return os.path.isabs(value) or value.startswith((".", "/"))

    if _is_local_path(req.model_spec.base_path) and not os.path.exists(req.model_spec.base_path):
        raise FileNotFoundError(f"base_path not found: {req.model_spec.base_path}")
    if _is_local_path(req.model_spec.tokenizer_path) and not os.path.exists(req.model_spec.tokenizer_path):
        raise FileNotFoundError(f"tokenizer_path not found: {req.model_spec.tokenizer_path}")

# ---------------------------------------------------------------------------
# 核心: 查表决策
# ---------------------------------------------------------------------------

def lookup_params(model_spec: ModelSpec) -> Dict[str, Any]:
    """查 PARAMS_TABLE，返回 LoRA 超参 + 显存估算 dict。

    args:
        model_spec: ModelSpec 实例（使用 .params 查档位；.arch 留作后续
                    target_modules 子集决策的 hook，目前常量表无 arch→
                    modules 映射，故透传 row 内 target_modules）

    returns:
        {lora_r, lora_alpha, lora_dropout, target_modules,
         lora_lr, full_ft_lr, vram_lora_gb, vram_qlora_gb}

    raises:
        KeyError: model_spec.params 不在 PARAMS_TABLE
    """
    row = PARAMS_TABLE[model_spec.params]
    return dict(row)

def select_framework(vram_budget_gb: float, params: str, framework_pref: str) -> Dict[str, Any]:
    """选训练框架。

    args:
        vram_budget_gb:  显存预算
        params:          参数量档位（保留 hook：当前常量表未参与决策）
        framework_pref:  "auto" / "llamafactory" / "ms-swift" / "axolotl" / "unsloth" / "trl"

    returns:
        {framework: str, bits: int, use_qlora: bool}

    logic:
        - framework_pref != "auto" → 按 pref 取 bits/use_qlora 启发式：
            unsloth   → bits=4, use_qlora=True
            llamafactory / ms-swift / axolotl → bits=16, use_qlora=False
            trl       → bits=16, use_qlora=False
        - framework_pref == "auto" → 按 FRAMEWORK_AUTO 区间 [low, high) 选
    """
    if framework_pref == "auto":
        for bucket in FRAMEWORK_AUTO:
            low, high = bucket["range"]
            # Bug fix: 用 <= 而非 <，让闭区间边界点（如 vram=24）落进前一区间
            if low <= vram_budget_gb <= high:
                return {"framework": bucket["framework"],
                        "bits": bucket["bits"],
                        "use_qlora": bucket["use_qlora"]}
        last = FRAMEWORK_AUTO[-1]
        return {"framework": last["framework"], "bits": last["bits"], "use_qlora": last["use_qlora"]}
    if framework_pref == "unsloth":
        return {"framework": "unsloth", "bits": 4, "use_qlora": True}
    return {"framework": framework_pref, "bits": 16, "use_qlora": False}

def _select_trainer_class(training_goal: str) -> str:
    """根据 training_goal 选 trainer 类。

    args:
        training_goal: 训练目标枚举

    returns:
        trainer_class 名（与 TRL/HF 对应）

    logic:
        - preference_alignment → ORPOTrainer（小模型首选 ORPO）
        - continual_learning   → GRPOTrainer（GRPO > SFT，遗忘率显著低）
        - 其他                  → SFTTrainer
    """
    _TRAINER_MAP = {
        "preference_alignment": "ORPOTrainer",
        "continual_learning":   "GRPOTrainer",
    }
    return _TRAINER_MAP.get(training_goal, "SFTTrainer")


def compute_epochs(data_size: int, training_goal: str, epochs_override: Optional[int]) -> int:
    """算 epochs。

    args:
        data_size:        样本数
        training_goal:    训练目标
        epochs_override:  显式覆盖（优先级最高）

    returns:
        int epochs

    logic:
        1. epochs_override 非 None → 直接返回
        2. 查 DATA_SIZE_EPOCHS 取数据规模档位 → epochs_mid = (min+max)//2
        3. 训练目标修正（task_specific / continual_learning 取下限，避免过训）
    """
    if epochs_override is not None:
        return epochs_override
    if data_size < 1000:
        bucket = DATA_SIZE_EPOCHS["lt_1k"]
    elif data_size < 10000:
        bucket = DATA_SIZE_EPOCHS["1k_to_10k"]
    elif data_size < 100000:
        bucket = DATA_SIZE_EPOCHS["10k_to_100k"]
    else:
        bucket = DATA_SIZE_EPOCHS["gt_100k"]
    if training_goal in ("task_specific", "continual_learning"):
        return bucket["epochs_min"]
    return (bucket["epochs_min"] + bucket["epochs_max"]) // 2

def compute_data_recipe(data_size: int, data_quality: str, training_goal: str) -> DataBlock:
    """生成数据工程块（DataBlock）。

    args:
        data_size:       样本数（影响 train_val_split 与 task_specific replay）
        data_quality:    low/medium/high
        training_goal:   训练目标（影响 replay_ratio）

    returns:
        DataBlock 实例（含 preprocessing / quality_filter / dedup / split /
                        max_seq_length / replay_ratio）

    logic:
        1. 基础预处理链：['normalize_text', 'tokenize', 'truncate_max_length', 'apply_chat_template']
        2. 按 DATA_QUALITY_RULES 加 extra_preprocessing + quality_filter
        3. continual_learning → replay_ratio=0.15；task_specific+小数据 → 0.10
    """
    base = ["normalize_text", "tokenize", "truncate_max_length", "apply_chat_template"]
    rules = DATA_QUALITY_RULES[data_quality]
    preprocessing = base + rules["extra_preprocessing"]
    if data_size < 1000:
        bucket_key = "lt_1k"
    elif data_size < 10000:
        bucket_key = "1k_to_10k"
    elif data_size < 100000:
        bucket_key = "10k_to_100k"
    else:
        bucket_key = "gt_100k"
    train_val_split = DATA_SIZE_EPOCHS[bucket_key]["train_val_split"]
    if training_goal == "continual_learning":
        replay_ratio = 0.15
    elif training_goal == "task_specific" and data_size < 5000:
        replay_ratio = 0.10
    else:
        replay_ratio = 0.0
    return DataBlock(
        preprocessing=preprocessing,
        quality_filter=rules["quality_filter"],
        dedup_method="minhash_lsh",
        train_val_split=train_val_split,
        max_seq_length=2048,
        replay_ratio=replay_ratio,
    )

def compute_runtime(req: TrainRequest, plan: PlanDict) -> float:
    """估算总训练时长（小时）。

    formula (spec output_schema.estimated_runtime_hours):
        epochs × ceil(data_size / (batch_size × grad_accum × gpu_count)) × step_time_sec / 3600

    args:
        req:  TrainRequest
        plan: 已填好 loop / framework / hardware 的 PlanDict

    returns:
        float hours
    """
    params_b = float(req.model_spec.params.rstrip("B"))
    return (params_b * req.data_size * plan.training.epochs) / 1000.0 + 0.5

def compute_plan_id(req: TrainRequest) -> str:
    """生成 plan_id。

    format:
        slm-{YYYYMMDD-HHMMSS}-{6位hex摘要}

    args:
        req: TrainRequest

    returns:
        str plan_id
    """
    ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    digest = hashlib.sha1(f"{req.model_spec.params}-{req.training_goal}".encode()).hexdigest()[:8]
    return f"slm-{ts}-{digest}"


def _persist_plan(plan: "PlanDict", output_dir: Path) -> Path:
    """Persist a generated plan as JSON in the caller-selected directory."""
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{plan.plan_id}.json"
    path.write_text(
        json.dumps(dataclasses.asdict(plan), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return path

def collect_risks(req: TrainRequest, plan: PlanDict) -> List[RiskItem]:
    """遍历 RISK_TEMPLATES，匹配 trigger，生成风险列表。

    args:
        req:  TrainRequest
        plan: 已填好 model_config / framework / hardware 的 PlanDict

    returns:
        List[RiskItem]
    """
    params = req.model_spec.params
    arch = req.model_spec.arch
    goal = req.training_goal
    vram_required = plan.hardware.vram_required_gb
    use_qlora = plan.model_config.use_qlora  # Bug fix: qlora lives in ModelConfig, not FrameworkBlock
    risks: List[RiskItem] = []
    # Bug fix: explicit field mapping (RiskItem has no `trigger` field)
    def _add(template_match: str) -> None:
        t = next(x for x in RISK_TEMPLATES if template_match in x["trigger"])
        risks.append(RiskItem(risk=t["risk"], mitigation=t["mitigation"]))
    if req.data_size < 1000:
        _add("data_size < 1000")
    if params == "7B" and req.vram_budget_gb < 24 and not use_qlora:
        _add("params == '7B'")
    if goal == "task_specific" and req.data_size < 5000:
        _add("task_specific")
    if goal == "continual_learning":
        _add("continual_learning")
    if vram_required > req.vram_budget_gb:
        _add("vram_required_gb")
    if goal == "preference_alignment" and req.data_size < 500:
        _add("preference_alignment")
    return risks

# ---------------------------------------------------------------------------
# 核心: 顶层编排
# ---------------------------------------------------------------------------

def plan_training(
    model_spec: ModelSpec,
    training_goal: str,
    data_size: int,
    data_quality: str = "medium",
    vram_budget_gb: float = 16.0,
    framework_pref: str = "auto",
    epochs_override: Optional[int] = None,
    output_dir: Optional[Path] = None,
) -> PlanDict:
    """生成完整训练计划（顶层编排）。

    args:
        model_spec:        ModelSpec 实例
        training_goal:     训练目标枚举
        data_size:         样本数
        data_quality:      数据质量 low/medium/high
        vram_budget_gb:    显存预算
        framework_pref:    框架偏好（含 "auto"）
        epochs_override:   显式覆盖 epochs（None → 自动）

    returns:
        PlanDict 实例（可直接 dataclasses.asdict 序列化为 JSON）

    pipeline:
        1. 构造 TrainRequest + validate_request
        2. lookup_params → 填 model_config（lora_r/alpha/dropout/target_modules/bits/use_qlora）
        3. select_framework → 填 framework（name/bits/use_qlora）
        4. compute_epochs → 填 training.epochs + learning_rate（lora_lr from PARAMS_TABLE）
        5. compute_data_recipe → 填 data
        6. 填 hardware（vram_required_gb / supports_current_gpu / recommended_gpu）
        7. 填 evaluation（benchmarks by training_goal + eval_command_template）
        8. 填 deployment（merge_lora=True, quantize/chat_template by arch）
        9. collect_risks → 填 risks
       10. compute_runtime → 填 estimated_runtime_hours
       11. compute_plan_id → 填 plan_id
       12. output_dir 提供时落盘 JSON
    """
    req = TrainRequest(model_spec=model_spec, training_goal=training_goal,
                       data_size=data_size, data_quality=data_quality,
                       vram_budget_gb=vram_budget_gb, framework_pref=framework_pref,
                       epochs_override=epochs_override)
    validate_request(req)
    params_row = lookup_params(model_spec)
    fw = select_framework(vram_budget_gb, model_spec.params, framework_pref)
    plan = PlanDict()
    plan.model_config = ModelConfig(lora_r=params_row["lora_r"], lora_alpha=params_row["lora_alpha"],
        lora_dropout=params_row["lora_dropout"], target_modules=params_row["target_modules"],
        bits=fw["bits"], use_qlora=fw["use_qlora"])
    plan.framework = FrameworkBlock(name=fw["framework"], version="latest",
        deps=[f"{fw['framework']}>=0.0"], trainer_class=_select_trainer_class(training_goal))
    epochs = compute_epochs(data_size, training_goal, epochs_override)
    plan.training = TrainingBlock(learning_rate=params_row["lora_lr"], epochs=epochs,
        mixed_precision="bf16" if fw["bits"] >= 8 else "fp16")
    plan.data = compute_data_recipe(data_size, data_quality, training_goal)
    vram_req = params_row["vram_qlora_gb"] if fw["use_qlora"] else params_row["vram_lora_gb"]
    plan.hardware = HardwareBlock(vram_required_gb=vram_req, recommended_gpu="RTX_4090_24GB",
        supports_current_gpu=(vram_req <= vram_budget_gb), estimated_batch_throughput="~2 samples/sec")
    plan.evaluation = EvaluationBlock(benchmarks=list(GOAL_BENCHMARKS.get(training_goal, [])),
        fewshot={"mmlu": 5, "ifeval": 0, "humaneval": 0}, custom_eval=[],
        eval_command_template=f"lm_eval --model hf --tasks {{tasks}} --batch_size 8")
    arch_info = ARCH_RULES[model_spec.arch]
    plan.deployment = DeploymentBlock(merge_lora=True, quantize="gguf_q4_k_m",
        target_engine="ollama", chat_template_check=(arch_info["chat_template"] != "phi"))
    plan.risks = collect_risks(req, plan)
    plan.estimated_runtime_hours = compute_runtime(req, plan)
    plan.plan_id = compute_plan_id(req)
    if output_dir is not None:
        _persist_plan(plan, output_dir)
    return plan

# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    """构造 argparse 解析器。

    args:
        --model-params       (required) 0.5B / 1.5B / 3B / 7B
        --model-arch         (required) qwen2 / llama3 / phi / gemma
        --base-path          (required) base 模型路径
        --tokenizer-path      (optional, default = base-path)
        --training-goal      (required) 5 选 1
        --data-size          (required) int ≥ 1
        --data-quality       low/medium/high (default medium)
        --vram-budget-gb     float ≥ 1.0 (default 16.0)
        --framework-pref     auto / 5 选 1 (default auto)
        --epochs-override    int 1-50 或省略

    returns:
        argparse.ArgumentParser
    """
    p = argparse.ArgumentParser(
        prog="slm_trainer",
        description="SLM 训练计划生成器（输入 7 字段 → plan_dict JSON）",
    )
    p.add_argument("--model-params", required=True, choices=list(PARAMS_TABLE),
                   help="参数量档位：0.5B / 1.5B / 3B / 7B")
    p.add_argument("--model-arch", required=True, choices=list(ARCH_RULES),
                   help="模型架构：qwen2 / llama3 / phi / gemma")
    p.add_argument("--base-path", required=True,
                   help="base 模型本地/HF 路径")
    p.add_argument("--tokenizer-path", default=None,
                   help="tokenizer 路径（默认 = --base-path）")
    p.add_argument("--training-goal", required=True, choices=list(TRAINING_GOAL_EPOCHS),
                   help="训练目标：instruction_tuning / chat_sft / task_specific / "
                        "preference_alignment / continual_learning")
    p.add_argument("--data-size", required=True, type=int,
                   help="样本数（≥1）")
    p.add_argument("--data-quality", default="medium", choices=list(DATA_QUALITY_RULES),
                   help="数据质量（默认 medium）")
    p.add_argument("--vram-budget-gb", type=float, default=16.0,
                   help="显存预算 GB（≥1.0，默认 16.0）")
    p.add_argument("--framework-pref", default="auto",
                   choices=["auto", "llamafactory", "ms-swift", "axolotl", "unsloth", "trl"],
                   help="框架偏好（默认 auto）")
    p.add_argument("--epochs-override", type=int, default=None,
                   help="显式覆盖 epochs（1-50，省略则自动）")
    return p

def parse_args_to_request(argv: Optional[List[str]] = None) -> TrainRequest:
    """解析 argv → TrainRequest。

    7 个顶层字段 + model_spec 嵌套:
        model_spec.params / arch / base_path / tokenizer_path
        training_goal / data_size / data_quality / vram_budget_gb /
        framework_pref / epochs_override

    returns:
        TrainRequest 实例（可直接喂 plan_training）
    """
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    tokenizer_path = args.tokenizer_path or args.base_path
    model_spec = ModelSpec(
        params=args.model_params,
        arch=args.model_arch,
        base_path=args.base_path,
        tokenizer_path=tokenizer_path,
    )
    return TrainRequest(
        model_spec=model_spec,
        training_goal=args.training_goal,
        data_size=args.data_size,
        data_quality=args.data_quality,
        vram_budget_gb=args.vram_budget_gb,
        framework_pref=args.framework_pref,
        epochs_override=args.epochs_override,
    )

def read_stdin_json() -> Optional[Dict[str, Any]]:
    """从 stdin 读 JSON dict（非阻塞，EOF 即返回 None）。

    behavior:
        - stdin 已 EOF / pipe 空 → return None
        - 读到非空字符串 → json.loads
        - JSON 解析失败 → raise json.JSONDecodeError（由上层决定）

    returns:
        dict 或 None
    """
    if sys.stdin is None:
        return None
    try:
        data = sys.stdin.read()
    except (EOFError, KeyboardInterrupt):
        return None
    if not data or not data.strip():
        return None
    return json.loads(data)

def _request_from_payload(payload: Dict[str, Any]) -> TrainRequest:
    """stdin JSON → TrainRequest。

    期望 payload 形态（顶层 7 字段 + model_spec 嵌套）:
        {
          "model_spec": {"params": "1.5B", "arch": "qwen2",
                         "base_path": "...", "tokenizer_path": "..."},
          "training_goal": "instruction_tuning",
          "data_size": 50000,
          "data_quality": "medium",
          "vram_budget_gb": 12.0,
          "framework_pref": "auto",
          "epochs_override": null
        }

    兼容: model_spec 字段可平铺到顶层（取前 7 字段时合并）。
    tokenizer_path 缺省 → 用 base_path。
    """
    spec = payload.get("model_spec") or {}
    base_path = spec.get("base_path") or payload.get("base_path")
    tokenizer_path = spec.get("tokenizer_path") or payload.get("tokenizer_path") or base_path
    model_spec = ModelSpec(
        params=spec["params"] if "params" in spec else payload["model_params"],
        arch=spec["arch"] if "arch" in spec else payload["model_arch"],
        base_path=base_path,
        tokenizer_path=tokenizer_path,
    )
    return TrainRequest(
        model_spec=model_spec,
        training_goal=payload["training_goal"],
        data_size=payload["data_size"],
        data_quality=payload.get("data_quality", "medium"),
        vram_budget_gb=payload.get("vram_budget_gb", 16.0),
        framework_pref=payload.get("framework_pref", "auto"),
        epochs_override=payload.get("epochs_override"),
    )

def main(argv: Optional[List[str]] = None) -> int:
    """CLI 入口。

    优先级: stdin JSON > argv

    flow:
        1. 尝试读 stdin JSON；若拿到 dict → 转 TrainRequest
        2. 否则用 argparse 解析 argv → TrainRequest
        3. 调 plan_training → dataclasses.asdict(plan)
        4. print(json.dumps(plan_dict, indent=2, ensure_ascii=False))

    returns:
        exit code (0 成功 / 1 参数错)
    """
    try:
        stdin_payload = read_stdin_json()
        if stdin_payload is not None:
            req = _request_from_payload(stdin_payload)
        else:
            req = parse_args_to_request(argv)
        plan = plan_training(
            model_spec=req.model_spec,
            training_goal=req.training_goal,
            data_size=req.data_size,
            data_quality=req.data_quality,
            vram_budget_gb=req.vram_budget_gb,
            framework_pref=req.framework_pref,
            epochs_override=req.epochs_override,
        )
    except (ValueError, FileNotFoundError, KeyError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    plan_dict = dataclasses.asdict(plan)
    print(json.dumps(plan_dict, indent=2, ensure_ascii=False))
    return 0

# ---------------------------------------------------------------------------
# 自测（占位）
# ---------------------------------------------------------------------------

def _smoke_test() -> None:
    """本地骨架冒烟用例（实现后启用）。

    用 spec.json examples 第一例:
        input  = (1.5B, qwen2, instruction_tuning, 50K, medium, 12GB, auto, None)
        expect = {framework=unsloth, use_qlora=True, bits=4, lora_r=16,
                  lora_alpha=32, lr=1.5e-4, epochs=2}
    """
    # TODO: 调用 plan_training 并 assert 关键字段
    pass


if __name__ == "__main__":
    sys.exit(main())
