"""slm_trainer.py — SLM training plan generator (skeleton)

Source knowledge:
    /home/bwang/vaults/ruscli/Forge/03-模型训练/2026-09-16-SLM训练认知框架-参数×目标判断矩阵.md

Skeleton v0.1.0 — emits skeleton only: imports / constants / dataclasses / function
signatures / docstrings. Concrete business implementations are left to later rounds.
Phase 3 plans to fill them in function by function with MiniMax-M2.7.

Input: stdin JSON or argparse (model_spec, training_goal, data_size, data_quality,
     vram_budget_gb, framework_pref, epochs_override)
Output: plan_dict (stdout JSON, indent=2)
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
# Constants: decision matrices (source: spec.json + vault notes §2/§3/§4)
# ---------------------------------------------------------------------------

# Model parameter tier -> LoRA hyperparams + VRAM estimate (§2 table)
# Note: spec is aligned — PARAMS_TABLE consolidates lora_r/lora_alpha/lora_dropout/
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

# Training goal -> default epochs (spec by_goal table)
TRAINING_GOAL_EPOCHS: Dict[str, int] = {
    "instruction_tuning": 3,
    "chat_sft": 3,
    "task_specific": 2,
    "preference_alignment": 2,
    "continual_learning": 2,
}

# VRAM budget -> automatic framework selection (spec by_vram_budget_gb.auto_selection)
# Intervals are left-closed right-open [low, high)
FRAMEWORK_AUTO: List[Dict[str, Any]] = [
    {"range": [0, 8],  "framework": "unsloth",      "bits": 4,  "use_qlora": True},
    {"range": [8, 12], "framework": "unsloth",      "bits": 4,  "use_qlora": True},
    {"range": [12, 24],"framework": "llamafactory", "bits": 16, "use_qlora": False},
    {"range": [24, 40],"framework": "ms-swift",     "bits": 16, "use_qlora": False},
    {"range": [40, 80],"framework": "axolotl",      "bits": 16, "use_qlora": False},
]

# Data size -> epochs range (spec by_data_size)
DATA_SIZE_EPOCHS: Dict[str, Dict[str, Any]] = {
    "lt_1k":        {"epochs_min": 5, "epochs_max": 10, "train_val_split": 0.10},
    "1k_to_10k":    {"epochs_min": 3, "epochs_max": 5,  "train_val_split": 0.10},
    "10k_to_100k":  {"epochs_min": 2, "epochs_max": 3,  "train_val_split": 0.05},
    "gt_100k":      {"epochs_min": 1, "epochs_max": 2,  "train_val_split": 0.02},
}

# Data quality -> filter strictness (spec by_data_quality)
DATA_QUALITY_RULES: Dict[str, Dict[str, Any]] = {
    "low":    {"quality_filter": "loose",     "extra_preprocessing": ["deduplicate_aggressive", "language_id_filter", "toxicity_filter"]},
    "medium": {"quality_filter": "moderate",  "extra_preprocessing": ["deduplicate", "length_filter"]},
    "high":   {"quality_filter": "strict",    "extra_preprocessing": ["length_filter", "manual_review_sample"]},
}

# Architecture -> chat_template + framework preference (spec by_arch)
ARCH_RULES: Dict[str, Dict[str, str]] = {
    "qwen2":  {"chat_template": "chatml", "framework_bias": "ms-swift"},
    "llama3": {"chat_template": "llama3", "framework_bias": "llamafactory"},
    "phi":    {"chat_template": "phi",    "framework_bias": "trl"},
    "gemma":  {"chat_template": "gemma",  "framework_bias": "llamafactory"},
}

# Training goal -> benchmark recommendations (vault §6.1)
GOAL_BENCHMARKS: Dict[str, List[str]] = {
    "instruction_tuning":    ["mmlu", "ifeval"],
    "chat_sft":              ["mt_bench", "ifeval"],
    "task_specific":         ["humaneval", "mbpp"],
    "preference_alignment":  ["ifeval"],
    "continual_learning":    ["mmlu", "hellaswag"],
}

# Training goal -> stage + loss + alignment_method
GOAL_STAGE: Dict[str, Dict[str, Any]] = {
    "instruction_tuning":   {"stage": "SFT",         "loss": "next_token_ce_on_response", "alignment_method": None},
    "chat_sft":             {"stage": "SFT",         "loss": "next_token_ce_on_response", "alignment_method": "optional_DPO_after_SFT"},
    "task_specific":        {"stage": "SFT",         "loss": "next_token_ce_on_output",   "alignment_method": None},
    "preference_alignment": {"stage": "DPO_or_ORPO", "loss": "preference_pairwise",      "alignment_method": "ORPO_recommended_for_SLM"},
    "continual_learning":   {"stage": "SFT_or_GRPO", "loss": "next_token_ce",            "alignment_method": "GRPO_preferred_less_forgetting"},
}

# Risk templates (spec risk_templates; static constants in the skeleton,
# trigger matching happens in the implementation)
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
# Dataclass: input
# ---------------------------------------------------------------------------

@dataclass
class ModelSpec:
    """Model spec — the model_spec input model.

    fields:
        params: parameter tier ∈ {"0.5B", "1.5B", "3B", "7B"}
        arch:   architecture ∈ {"qwen2", "llama3", "phi", "gemma"}
        base_path:       local/HF path to the base model
        tokenizer_path:  tokenizer path (usually the same dir as base_path)
    """
    params: str
    arch: str
    base_path: str
    tokenizer_path: str

@dataclass
class TrainRequest:
    """Full training request — top-level input.

    fields:
        model_spec:        ModelSpec instance
        training_goal:     training goal enum
        data_size:         number of samples
        data_quality:      data quality low/medium/high
        vram_budget_gb:    VRAM budget
        framework_pref:    framework preference (includes "auto")
        epochs_override:   explicit epochs override (None -> automatic)
    """
    model_spec: ModelSpec
    training_goal: str
    data_size: int
    data_quality: str = "medium"
    vram_budget_gb: float = 16.0
    framework_pref: str = "auto"
    epochs_override: Optional[int] = None

# ---------------------------------------------------------------------------
# Dataclass: output (plan_dict top-level fields)
# ---------------------------------------------------------------------------

@dataclass
class ModelConfig:
    """LoRA config block (plan_dict.model_config).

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
    """Training hyperparameter block (plan_dict.training).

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
    """Data engineering block (plan_dict.data).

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
    """Training framework block (plan_dict.framework).

    fields:
        name, version, deps, trainer_class
    """
    name: str = "llamafactory"
    version: str = ""
    deps: List[str] = field(default_factory=list)
    trainer_class: str = "SFTTrainer"

@dataclass
class HardwareBlock:
    """Hardware block (plan_dict.hardware).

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
    """Evaluation block (plan_dict.evaluation).

    fields:
        benchmarks, fewshot, custom_eval, eval_command_template
    """
    benchmarks: List[str] = field(default_factory=list)
    fewshot: Dict[str, int] = field(default_factory=dict)
    custom_eval: List[str] = field(default_factory=list)
    eval_command_template: str = ""

@dataclass
class DeploymentBlock:
    """Deployment block (plan_dict.deployment).

    fields:
        merge_lora, quantize, target_engine, chat_template_check
    """
    merge_lora: bool = True
    quantize: str = "gguf_q4_k_m"
    target_engine: str = "ollama"
    chat_template_check: bool = True

@dataclass
class RiskItem:
    """Single risk item (plan_dict.risks[*])."""
    risk: str
    mitigation: str

@dataclass
class PlanDict:
    """Full training plan (plan_dict).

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
# Validation
# ---------------------------------------------------------------------------

def validate_request(req: TrainRequest) -> None:
    """Validate the request.

    Out-of-range / not-in-enum -> raises ValueError. File existence checks raise
    FileNotFoundError.

    rules (per spec.error_handling.validation_rules):
        - model_spec.params ∈ {"0.5B","1.5B","3B","7B"}
        - training_goal    ∈ {"instruction_tuning", "chat_sft", "task_specific",
                              "preference_alignment", "continual_learning"}
        - vram_budget_gb   >= 1.0
        - data_size        >= 1
        - epochs_override  in [1, 50] if not None
        - data_quality     ∈ {"low", "medium", "high"}
        - model_spec.arch  ∈ {"qwen2", "llama3", "phi", "gemma"}
        - model_spec.base_path / tokenizer_path, when local paths, must exist;
          non-path shapes (e.g. qwen3-8b-v10) are treated as plannable model ids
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
        """True when the value looks like a local filesystem path (abs or ./ /)."""
        return os.path.isabs(value) or value.startswith((".", "/"))

    if _is_local_path(req.model_spec.base_path) and not os.path.exists(req.model_spec.base_path):
        raise FileNotFoundError(f"base_path not found: {req.model_spec.base_path}")
    if _is_local_path(req.model_spec.tokenizer_path) and not os.path.exists(req.model_spec.tokenizer_path):
        raise FileNotFoundError(f"tokenizer_path not found: {req.model_spec.tokenizer_path}")

# ---------------------------------------------------------------------------
# Core: table-driven decisions
# ---------------------------------------------------------------------------

def lookup_params(model_spec: ModelSpec) -> Dict[str, Any]:
    """Look up PARAMS_TABLE; return the LoRA hyperparams + VRAM estimate dict.

    args:
        model_spec: ModelSpec instance (uses .params to look up the tier; .arch is
                    kept as a hook for future target_modules subset decisions — the
                    constant table has no arch->modules mapping yet, so target_modules
                    is passed through from the row)

    returns:
        {lora_r, lora_alpha, lora_dropout, target_modules,
         lora_lr, full_ft_lr, vram_lora_gb, vram_qlora_gb}

    raises:
        KeyError: model_spec.params not in PARAMS_TABLE
    """
    row = PARAMS_TABLE[model_spec.params]
    return dict(row)

def select_framework(vram_budget_gb: float, params: str, framework_pref: str) -> Dict[str, Any]:
    """Select the training framework.

    args:
        vram_budget_gb:  VRAM budget
        params:          parameter tier (hook kept; not used in the current decision table)
        framework_pref:  "auto" / "llamafactory" / "ms-swift" / "axolotl" / "unsloth" / "trl"

    returns:
        {framework: str, bits: int, use_qlora: bool}

    logic:
        - framework_pref != "auto" -> per-pref bits/use_qlora heuristic:
            unsloth   -> bits=4, use_qlora=True
            llamafactory / ms-swift / axolotl -> bits=16, use_qlora=False
            trl       -> bits=16, use_qlora=False
        - framework_pref == "auto" -> pick by FRAMEWORK_AUTO interval [low, high)
    """
    if framework_pref == "auto":
        for bucket in FRAMEWORK_AUTO:
            low, high = bucket["range"]
            # Bug fix: use <= instead of < so closed-interval boundary points
            # (e.g. vram=24) fall into the previous bucket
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
    """Pick the trainer class by training_goal.

    args:
        training_goal: training goal enum

    returns:
        trainer_class name (corresponding to TRL/HF)

    logic:
        - preference_alignment -> ORPOTrainer (ORPO preferred for small models)
        - continual_learning   -> GRPOTrainer (GRPO > SFT, significantly lower forgetting)
        - others               -> SFTTrainer
    """
    _TRAINER_MAP = {
        "preference_alignment": "ORPOTrainer",
        "continual_learning":   "GRPOTrainer",
    }
    return _TRAINER_MAP.get(training_goal, "SFTTrainer")


def compute_epochs(data_size: int, training_goal: str, epochs_override: Optional[int]) -> int:
    """Compute epochs.

    args:
        data_size:        number of samples
        training_goal:    training goal
        epochs_override:  explicit override (highest priority)

    returns:
        int epochs

    logic:
        1. epochs_override not None -> return directly
        2. look up DATA_SIZE_EPOCHS for the data-size tier -> epochs_mid = (min+max)//2
        3. training-goal correction (task_specific / continual_learning take the
           lower bound to avoid overtraining)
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
    """Generate the data engineering block (DataBlock).

    args:
        data_size:       number of samples (affects train_val_split and task_specific replay)
        data_quality:    low/medium/high
        training_goal:   training goal (affects replay_ratio)

    returns:
        DataBlock instance (with preprocessing / quality_filter / dedup / split /
                            max_seq_length / replay_ratio)

    logic:
        1. base preprocessing chain: ['normalize_text', 'tokenize', 'truncate_max_length', 'apply_chat_template']
        2. add extra_preprocessing + quality_filter per DATA_QUALITY_RULES
        3. continual_learning -> replay_ratio=0.15; task_specific + small data -> 0.10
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
    """Estimate total training time (hours).

    formula (spec output_schema.estimated_runtime_hours):
        epochs × ceil(data_size / (batch_size × grad_accum × gpu_count)) × step_time_sec / 3600

    args:
        req:  TrainRequest
        plan: PlanDict with loop / framework / hardware already filled

    returns:
        float hours
    """
    params_b = float(req.model_spec.params.rstrip("B"))
    return (params_b * req.data_size * plan.training.epochs) / 1000.0 + 0.5

def compute_plan_id(req: TrainRequest) -> str:
    """Generate plan_id.

    format:
        slm-{YYYYMMDD-HHMMSS}-{6-hex digest}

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
    """Walk RISK_TEMPLATES, match triggers, and build the risk list.

    args:
        req:  TrainRequest
        plan: PlanDict with model_config / framework / hardware already filled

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
        """Find the first RISK_TEMPLATES entry whose trigger contains the match and append it."""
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
# Core: top-level orchestration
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
    """Generate the full training plan (top-level orchestration).

    args:
        model_spec:        ModelSpec instance
        training_goal:     training goal enum
        data_size:         number of samples
        data_quality:      data quality low/medium/high
        vram_budget_gb:    VRAM budget
        framework_pref:    framework preference (includes "auto")
        epochs_override:   explicit epochs override (None -> automatic)

    returns:
        PlanDict instance (serializable to JSON via dataclasses.asdict)

    pipeline:
        1. build TrainRequest + validate_request
        2. lookup_params -> fill model_config (lora_r/alpha/dropout/target_modules/bits/use_qlora)
        3. select_framework -> fill framework (name/bits/use_qlora)
        4. compute_epochs -> fill training.epochs + learning_rate (lora_lr from PARAMS_TABLE)
        5. compute_data_recipe -> fill data
        6. fill hardware (vram_required_gb / supports_current_gpu / recommended_gpu)
        7. fill evaluation (benchmarks by training_goal + eval_command_template)
        8. fill deployment (merge_lora=True, quantize/chat_template by arch)
        9. collect_risks -> fill risks
       10. compute_runtime -> fill estimated_runtime_hours
       11. compute_plan_id -> fill plan_id
       12. when output_dir is provided, persist the JSON to disk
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
    """Build the argparse parser.

    args:
        --model-params       (required) 0.5B / 1.5B / 3B / 7B
        --model-arch         (required) qwen2 / llama3 / phi / gemma
        --base-path          (required) base model path
        --tokenizer-path      (optional, default = base-path)
        --training-goal      (required) one of 5
        --data-size          (required) int ≥ 1
        --data-quality       low/medium/high (default medium)
        --vram-budget-gb     float ≥ 1.0 (default 16.0)
        --framework-pref     auto / one of 5 (default auto)
        --epochs-override    int 1-50 or omitted

    returns:
        argparse.ArgumentParser
    """
    p = argparse.ArgumentParser(
        prog="slm_trainer",
        description="SLM training plan generator (7 input fields -> plan_dict JSON)",
    )
    p.add_argument("--model-params", required=True, choices=list(PARAMS_TABLE),
                   help="parameter tier: 0.5B / 1.5B / 3B / 7B")
    p.add_argument("--model-arch", required=True, choices=list(ARCH_RULES),
                   help="model architecture: qwen2 / llama3 / phi / gemma")
    p.add_argument("--base-path", required=True,
                   help="base model local/HF path")
    p.add_argument("--tokenizer-path", default=None,
                   help="tokenizer path (default = --base-path)")
    p.add_argument("--training-goal", required=True, choices=list(TRAINING_GOAL_EPOCHS),
                   help="training goal: instruction_tuning / chat_sft / task_specific / "
                        "preference_alignment / continual_learning")
    p.add_argument("--data-size", required=True, type=int,
                   help="number of samples (>=1)")
    p.add_argument("--data-quality", default="medium", choices=list(DATA_QUALITY_RULES),
                   help="data quality (default medium)")
    p.add_argument("--vram-budget-gb", type=float, default=16.0,
                   help="VRAM budget in GB (>=1.0, default 16.0)")
    p.add_argument("--framework-pref", default="auto",
                   choices=["auto", "llamafactory", "ms-swift", "axolotl", "unsloth", "trl"],
                   help="framework preference (default auto)")
    p.add_argument("--epochs-override", type=int, default=None,
                   help="explicit epochs override (1-50; omit for automatic)")
    return p

def parse_args_to_request(argv: Optional[List[str]] = None) -> TrainRequest:
    """Parse argv -> TrainRequest.

    7 top-level fields + model_spec nesting:
        model_spec.params / arch / base_path / tokenizer_path
        training_goal / data_size / data_quality / vram_budget_gb /
        framework_pref / epochs_override

    returns:
        TrainRequest instance (feedable to plan_training directly)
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
    """Read a JSON dict from stdin (non-blocking; EOF returns None).

    behavior:
        - stdin already EOF / empty pipe -> return None
        - non-empty string read -> json.loads
        - JSON parse failure -> raise json.JSONDecodeError (caller decides)

    returns:
        dict or None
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
    """stdin JSON -> TrainRequest.

    Expected payload shape (7 top-level fields + model_spec nesting):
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

    Compatibility: model_spec fields may be flattened to the top level (merged
    when taking the first 7 fields). Missing tokenizer_path -> use base_path.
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
    """CLI entry point.

    Priority: stdin JSON > argv

    flow:
        1. try reading stdin JSON; if a dict is obtained -> convert to TrainRequest
        2. otherwise parse argv with argparse -> TrainRequest
        3. call plan_training -> dataclasses.asdict(plan)
        4. print(json.dumps(plan_dict, indent=2, ensure_ascii=False))

    returns:
        exit code (0 success / 1 argument error)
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
# Self-test (placeholder)
# ---------------------------------------------------------------------------

def _smoke_test() -> None:
    """Local skeleton smoke case (enable after implementation).

    Uses the first example from spec.json examples:
        input  = (1.5B, qwen2, instruction_tuning, 50K, medium, 12GB, auto, None)
        expect = {framework=unsloth, use_qlora=True, bits=4, lora_r=16,
                  lora_alpha=32, lr=1.5e-4, epochs=2}
    """
    # TODO: call plan_training and assert key fields
    pass


if __name__ == "__main__":
    sys.exit(main())
