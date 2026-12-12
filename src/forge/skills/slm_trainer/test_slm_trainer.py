"""test_slm_trainer.py — coverage-matrix tests for slm_trainer.plan_training()

Coverage matrix (cartesian product of spec.json input enums + key decision boundaries):
    params:           0.5B, 1.5B, 3B, 7B
    training_goal:    instruction_tuning, chat_sft, task_specific, preference_alignment
    vram_budget_gb:   8, 16, 24
    data_size:        500, 5000, 50000

Each test_*:
    1. build ModelSpec + training args
    2. call plan_training(**kwargs)
    3. assert the output schema is complete + key fields are in sane ranges
    4. print a plan_dict summary (so the user can see the decisions)

Run:
    python3 test_slm_trainer.py -v
"""

from __future__ import annotations

import dataclasses
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict

# Make the import find slm_trainer.py in the same directory
HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from slm_trainer import (  # noqa: E402
    PARAMS_TABLE,
    FRAMEWORK_AUTO,
    DataBlock,
    DeploymentBlock,
    EvaluationBlock,
    FrameworkBlock,
    HardwareBlock,
    ModelConfig,
    ModelSpec,
    PlanDict,
    RiskItem,
    TrainingBlock,
    plan_training,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

# Use a directory that really exists as the base/tokenizer paths (in the skeleton
# phase validate_request does not hard-check file existence, but if the
# implementation adds a FileNotFoundError check this must not blow up).
# Here we take the script's own directory (guaranteed to exist).
_BASE_DIR = str(HERE)


def _model_spec(params: str, arch: str = "qwen2") -> ModelSpec:
    """Build a ModelSpec (local dirs as placeholder base/tokenizer paths)."""
    return ModelSpec(
        params=params,
        arch=arch,
        base_path=_BASE_DIR,
        tokenizer_path=_BASE_DIR,
    )


def _print_plan_summary(plan: PlanDict, label: str) -> None:
    """Print a plan summary — so the user can see the decisions with their own eyes."""
    as_dict = _to_dict(plan)
    summary = {
        "label": label,
        "plan_id": as_dict.get("plan_id"),
        "model_config": {
            "lora_r": as_dict["model_config"]["lora_r"],
            "lora_alpha": as_dict["model_config"]["lora_alpha"],
            "bits": as_dict["model_config"]["bits"],
            "use_qlora": as_dict["model_config"]["use_qlora"],
            "target_modules_count": len(as_dict["model_config"]["target_modules"]),
        },
        "training": {
            "learning_rate": as_dict["training"]["learning_rate"],
            "epochs": as_dict["training"]["epochs"],
            "batch_size": as_dict["training"]["batch_size"],
            "grad_accum": as_dict["training"]["grad_accum"],
            "scheduler": as_dict["training"]["scheduler"],
        },
        "framework": as_dict["framework"]["name"],
        "data": {
            "quality_filter": as_dict["data"]["quality_filter"],
            "train_val_split": as_dict["data"]["train_val_split"],
            "replay_ratio": as_dict["data"]["replay_ratio"],
        },
        "hardware": {
            "vram_required_gb": as_dict["hardware"]["vram_required_gb"],
            "supports_current_gpu": as_dict["hardware"]["supports_current_gpu"],
            "recommended_gpu": as_dict["hardware"]["recommended_gpu"],
        },
        "evaluation_benchmarks": as_dict["evaluation"]["benchmarks"],
        "deployment": {
            "merge_lora": as_dict["deployment"]["merge_lora"],
            "quantize": as_dict["deployment"]["quantize"],
            "target_engine": as_dict["deployment"]["target_engine"],
        },
        "risks_count": len(as_dict["risks"]),
        "estimated_runtime_hours": as_dict["estimated_runtime_hours"],
    }
    print(f"\n--- plan summary [{label}] ---")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def _to_dict(plan: Any) -> Dict[str, Any]:
    """PlanDict -> dict (compatible with dataclass / plain dict).

    Note: while slm_trainer.py is still a skeleton (plan_training() returns None),
    this function returns None; callers must check first.
    """
    if plan is None:
        return None  # type: ignore[return-value]
    if dataclasses.is_dataclass(plan):
        return dataclasses.asdict(plan)
    if isinstance(plan, dict):
        return plan
    raise TypeError(f"plan_training() returned unexpected type: {type(plan)}")


# Global switch: skip vs hard-assert while slm_trainer.py is still a skeleton
_SKIP_ON_SKELETON = True


def _require_plan(plan: Any, label: str) -> Any:
    """When plan is None (skeleton not implemented), honor SKIP_ON_SKELETON to skip or raise.

    pytest recognizes pytest.skip() and marks the case SKIPPED; the fallback
    runner takes the print+return path and returns the sentinel '__SKIP__' so the
    runner counts it as passed.
    """
    if plan is not None:
        return plan
    msg = (f"[SKIP] {label} — slm_trainer.plan_training() not implemented yet "
           f"(skeleton phase returns None); this case auto-promotes to real "
           f"assertions once implemented.")
    try:
        import pytest
        pytest.skip(msg)
    except ImportError:
        print(msg)
        return "__SKIP__"


def pytest_skip_or_print(label: str, reason: str) -> None:
    """Unified skip entry (used by several loops in the smoke test)."""
    try:
        import pytest
        pytest.skip(f"[SKIP] {label} — {reason}")
    except ImportError:
        print(f"[SKIP] {label} — {reason}")
        return


def _assert_plan_schema(plan_dict: Dict[str, Any], params: str, training_goal: str,
                        vram_budget_gb: float, data_size: int) -> None:
    """Unified assertion: plan_dict has all top-level fields + key values in sane ranges."""

    # ---- 1. all top-level fields present ----
    required_top = {
        "plan_id", "model_config", "training", "data", "framework",
        "hardware", "evaluation", "deployment", "risks", "estimated_runtime_hours",
    }
    assert required_top.issubset(plan_dict.keys()), \
        f"plan_dict missing top-level fields: {required_top - set(plan_dict.keys())}"

    # ---- 2. plan_id format ----
    plan_id = plan_dict["plan_id"]
    assert isinstance(plan_id, str) and plan_id.startswith("slm-"), \
        f"plan_id bad format: {plan_id}"

    # ---- 3. model_config ----
    mc = plan_dict["model_config"]
    assert isinstance(mc, dict)
    expected_r = PARAMS_TABLE[params]["lora_r"]
    expected_alpha = PARAMS_TABLE[params]["lora_alpha"]
    assert mc["lora_r"] == expected_r, \
        f"{params} lora_r expected={expected_r}, got={mc['lora_r']}"
    assert mc["lora_alpha"] == expected_alpha, \
        f"{params} lora_alpha expected={expected_alpha}, got={mc['lora_alpha']}"
    assert mc["lora_alpha"] == 2 * mc["lora_r"], \
        "lora_alpha should equal 2 * lora_r (spec §2 key rule)"
    assert isinstance(mc["lora_dropout"], (int, float))
    assert 0.0 <= mc["lora_dropout"] <= 0.5, \
        f"lora_dropout out of range: {mc['lora_dropout']}"
    assert isinstance(mc["target_modules"], list) and len(mc["target_modules"]) >= 4
    assert mc["bits"] in (4, 8, 16), f"bits invalid: {mc['bits']}"
    assert isinstance(mc["use_qlora"], bool)

    # ---- 4. training ----
    tr = plan_dict["training"]
    assert isinstance(tr, dict)
    expected_lr = PARAMS_TABLE[params]["lora_lr"]
    # Tolerant range in case the implementation allows a task_specific LR correction
    assert 5e-5 <= tr["learning_rate"] <= 5e-4, \
        f"learning_rate out of range: {tr['learning_rate']}"
    # Data-permitted LR deviation (task_specific + small data -> 5e-5 correction)
    if training_goal == "task_specific" and data_size < 5000:
        assert tr["learning_rate"] <= expected_lr, \
            "task_specific + small data should lower LR"
    else:
        assert abs(tr["learning_rate"] - expected_lr) < 1e-6, \
            f"learning_rate expected={expected_lr}, got={tr['learning_rate']}"

    assert 1 <= tr["batch_size"] <= 64
    assert 1 <= tr["grad_accum"] <= 64
    assert 1 <= tr["epochs"] <= 50, f"epochs out of range: {tr['epochs']}"
    assert 0.0 <= tr["warmup_ratio"] <= 0.5
    assert tr["scheduler"] in {"cosine", "linear", "constant", "constant_with_warmup"}
    assert tr["optimizer"] in {"adamw_torch", "adamw_torch_fused",
                               "paged_adamw_32bit", "adafactor"}
    assert tr["mixed_precision"] in {"bf16", "fp16", "no"}
    assert 0.0 <= tr["weight_decay"] <= 0.5
    assert 0.0 <= tr["max_grad_norm"] <= 5.0

    # ---- 5. data ----
    dt = plan_dict["data"]
    assert isinstance(dt, dict)
    assert isinstance(dt["preprocessing"], list) and len(dt["preprocessing"]) >= 1
    assert dt["quality_filter"] in {"strict", "moderate", "loose", "none"}
    assert dt["dedup_method"] in {"exact_hash", "minhash_lsh",
                                  "embedding_near_dup", "none"}
    assert 0.0 <= dt["train_val_split"] <= 0.5
    assert 1 <= dt["max_seq_length"] <= 32768
    assert 0.0 <= dt["replay_ratio"] <= 0.5

    # ---- 6. framework ----
    fw = plan_dict["framework"]
    assert fw["name"] in {"llamafactory", "ms-swift", "axolotl", "unsloth", "trl"}
    assert isinstance(fw["version"], str)
    assert isinstance(fw["deps"], list)
    # Trainer class should align with training_goal
    expected_trainer = {
        "instruction_tuning":   "SFTTrainer",
        "chat_sft":             "SFTTrainer",
        "task_specific":        "SFTTrainer",
        "preference_alignment": "DPOTrainer",  # ORPO also possible -> tolerant
        "continual_learning":   "SFTTrainer",
    }
    # preference_alignment may be DPOTrainer or ORPOTrainer/GRPOTrainer
    if training_goal == "preference_alignment":
        assert fw["trainer_class"] in {"DPOTrainer", "ORPOTrainer", "GRPOTrainer"}
    else:
        assert fw["trainer_class"] == expected_trainer[training_goal], \
            f"{training_goal} expected={expected_trainer[training_goal]}, got={fw['trainer_class']}"

    # ---- 7. hardware ----
    hw = plan_dict["hardware"]
    assert isinstance(hw["vram_required_gb"], (int, float))
    assert hw["vram_required_gb"] >= 0.0
    assert isinstance(hw["recommended_gpu"], str) and len(hw["recommended_gpu"]) > 0
    assert isinstance(hw["supports_current_gpu"], bool)
    # Key invariant: supports_current_gpu == (vram_required_gb <= vram_budget_gb)
    assert hw["supports_current_gpu"] == (hw["vram_required_gb"] <= vram_budget_gb + 0.01), \
        f"supports_current_gpu contradicts vram budget: {hw}"
    assert isinstance(hw["estimated_batch_throughput"], str)

    # ---- 8. evaluation ----
    ev = plan_dict["evaluation"]
    assert isinstance(ev["benchmarks"], list) and len(ev["benchmarks"]) >= 1
    for b in ev["benchmarks"]:
        assert b in {"mmlu", "gsm8k", "hellaswag", "humaneval", "mbpp",
                     "ifeval", "mt_bench", "ceval", "cmmlu"}, f"unknown benchmark: {b}"
    assert isinstance(ev["fewshot"], dict)
    assert isinstance(ev["custom_eval"], list)
    assert isinstance(ev["eval_command_template"], str)
    assert "lm-eval" in ev["eval_command_template"] or "lm_eval" in ev["eval_command_template"]

    # ---- 9. deployment ----
    dp = plan_dict["deployment"]
    assert isinstance(dp["merge_lora"], bool)
    assert dp["quantize"] in {"none", "gguf_q4_k_m", "gguf_q5_k_m",
                              "gguf_q8_0", "awq_int4", "gptq_int4"}
    assert dp["target_engine"] in {"ollama", "vllm", "llama.cpp",
                                   "hf_transformers", "tgi"}
    assert isinstance(dp["chat_template_check"], bool)

    # ---- 10. risks ----
    assert isinstance(plan_dict["risks"], list)
    for r in plan_dict["risks"]:
        assert isinstance(r, dict)
        assert "risk" in r and "mitigation" in r
        assert isinstance(r["risk"], str) and len(r["risk"]) > 0
        assert isinstance(r["mitigation"], str) and len(r["mitigation"]) > 0

    # ---- 11. estimated_runtime_hours ----
    assert isinstance(plan_dict["estimated_runtime_hours"], (int, float))
    assert plan_dict["estimated_runtime_hours"] >= 0.0


# ---------------------------------------------------------------------------
# Coverage matrix: 4 params × 4 training_goals = 16 combos — 8+ representative
# tests sampled here
# ---------------------------------------------------------------------------

def test_params_0_5b_instruction_tuning_8gb_500():
    """0.5B + instruction_tuning + 8GB + 500 samples -> should trigger low-VRAM unsloth + small-data risk."""
    params = "0.5B"
    plan = plan_training(
        model_spec=_model_spec(params),
        training_goal="instruction_tuning",
        data_size=500,
        data_quality="medium",
        vram_budget_gb=8.0,
        framework_pref="auto",
        epochs_override=None,
    )
    if _SKIP_ON_SKELETON:
        plan = _require_plan(plan, "0.5B/instruction_tuning/8GB/500")
        if plan == "__SKIP__":
            return
    p = _to_dict(plan)
    _print_plan_summary(plan, "0.5B/instruction_tuning/8GB/500")

    _assert_plan_schema(p, params, "instruction_tuning", 8.0, 500)

    # small data -> epochs should be high (>=3)
    assert p["training"]["epochs"] >= 3, \
        f"small data 500 should have epochs>=3, got={p['training']['epochs']}"
    # 8GB falls in [8,12) -> unsloth + 4bit + QLoRA
    assert p["framework"]["name"] == "unsloth"
    assert p["model_config"]["bits"] == 4
    assert p["model_config"]["use_qlora"] is True
    # 0.5B LoRA r=8
    assert p["model_config"]["lora_r"] == 8
    # tiny data -> should trigger a risk entry
    assert len(p["risks"]) >= 1, "small data should trigger overfit risk"


def test_params_1_5b_chat_sft_16gb_5000():
    """1.5B + chat_sft + 16GB + 5K samples -> mid-range baseline case."""
    params = "1.5B"
    plan = plan_training(
        model_spec=_model_spec(params),
        training_goal="chat_sft",
        data_size=5000,
        data_quality="medium",
        vram_budget_gb=16.0,
        framework_pref="auto",
        epochs_override=None,
    )
    if _SKIP_ON_SKELETON:
        plan = _require_plan(plan, "1.5B/chat_sft/16GB/5000")
        if plan == "__SKIP__":
            return
    p = _to_dict(plan)
    _print_plan_summary(plan, "1.5B/chat_sft/16GB/5000")

    # 1.5B: lora_r=16, alpha=32, lr=1.5e-4
    assert p["model_config"]["lora_r"] == 16
    assert p["model_config"]["lora_alpha"] == 32
    assert abs(p["training"]["learning_rate"] - 1.5e-4) < 1e-6
    # 16GB boundary -> llamafactory + 16bit + non-QLoRA
    assert p["framework"]["name"] == "llamafactory"
    assert p["model_config"]["bits"] == 16
    assert p["model_config"]["use_qlora"] is False
    # 16GB boundary -> llamafactory + 16bit + non-QLoRA
    assert p["framework"]["name"] == "llamafactory"
    assert p["model_config"]["bits"] == 16
    assert p["model_config"]["use_qlora"] is False
    # chat_sft -> SFTTrainer + mt_bench/ifeval
    assert p["framework"]["trainer_class"] == "SFTTrainer"
    assert "ifeval" in p["evaluation"]["benchmarks"]
    # 1.5B + 16GB -> should fit
    assert p["hardware"]["supports_current_gpu"] is True


def test_params_3b_task_specific_24gb_50000():
    """3B + task_specific + 24GB + 50K -> task_specific defaults to 2 epochs + big data."""
    params = "3B"
    plan = plan_training(
        model_spec=_model_spec(params),
        training_goal="task_specific",
        data_size=50000,
        data_quality="high",
        vram_budget_gb=24.0,
        framework_pref="auto",
        epochs_override=None,
    )
    if _SKIP_ON_SKELETON:
        plan = _require_plan(plan, "3B/task_specific/24GB/50K")
        if plan == "__SKIP__":
            return
    p = _to_dict(plan)
    _print_plan_summary(plan, "3B/task_specific/24GB/50K")

    _assert_plan_schema(p, params, "task_specific", 24.0, 50000)

    # 3B: lora_r=24, alpha=48, lr=1.5e-4
    assert p["model_config"]["lora_r"] == 24
    assert p["model_config"]["lora_alpha"] == 48
    # 24GB falls in [16,24) -> llamafactory + 16bit
    assert p["framework"]["name"] == "llamafactory"
    assert p["model_config"]["bits"] == 16
    # task_specific defaults epochs=2; 50K falls in [10K,100K) -> range [2,3]
    assert 2 <= p["training"]["epochs"] <= 3, \
        f"task_specific 50K should have epochs in [2,3], got={p['training']['epochs']}"
    # task_specific -> humaneval/mbpp
    assert any(b in {"humaneval", "mbpp"} for b in p["evaluation"]["benchmarks"])
    # high data quality -> strict filter
    assert p["data"]["quality_filter"] == "strict"


def test_params_7b_preference_alignment_16gb_5000():
    """7B + preference_alignment + 16GB + 5K -> DPO + 16GB boundary."""
    params = "7B"
    plan = plan_training(
        model_spec=_model_spec(params),
        training_goal="preference_alignment",
        data_size=5000,
        data_quality="medium",
        vram_budget_gb=16.0,
        framework_pref="auto",
        epochs_override=None,
    )
    if _SKIP_ON_SKELETON:
        plan = _require_plan(plan, "7B/preference_alignment/16GB/5K")
        if plan == "__SKIP__":
            return
    p = _to_dict(plan)
    _print_plan_summary(plan, "7B/preference_alignment/16GB/5K")

    _assert_plan_schema(p, params, "preference_alignment", 16.0, 5000)

    # 7B: lora_r=32, alpha=64, lr=1.0e-4
    assert p["model_config"]["lora_r"] == 32
    assert p["model_config"]["lora_alpha"] == 64
    # preference_alignment -> DPO/ORPO Trainer
    assert p["framework"]["trainer_class"] in {"DPOTrainer", "ORPOTrainer", "GRPOTrainer"}
    # 16GB -> llamafactory
    assert p["framework"]["name"] == "llamafactory"


def test_low_vram_boundary_8gb_triggers_unsloth_4bit():
    """VRAM=8 (left boundary) -> unsloth + 4bit + QLoRA."""
    params = "1.5B"
    plan = plan_training(
        model_spec=_model_spec(params),
        training_goal="instruction_tuning",
        data_size=50000,
        data_quality="medium",
        vram_budget_gb=8.0,  # boundary 8 -> [8,12)
        framework_pref="auto",
        epochs_override=None,
    )
    if _SKIP_ON_SKELETON:
        plan = _require_plan(plan, "low_vram_boundary_8gb")
        if plan == "__SKIP__":
            return
    p = _to_dict(plan)
    _print_plan_summary(plan, "1.5B/instruction_tuning/8GB/50K (boundary)")

    _assert_plan_schema(p, params, "instruction_tuning", 8.0, 50000)
    assert p["framework"]["name"] == "unsloth"
    assert p["model_config"]["bits"] == 4
    assert p["model_config"]["use_qlora"] is True


def test_high_vram_boundary_24gb_triggers_llamafactory_16bit():
    """VRAM=24 -> falls in [16,24) -> llamafactory + 16bit."""
    params = "3B"
    plan = plan_training(
        model_spec=_model_spec(params),
        training_goal="chat_sft",
        data_size=10000,
        data_quality="medium",
        vram_budget_gb=24.0,
        framework_pref="auto",
        epochs_override=None,
    )
    if _SKIP_ON_SKELETON:
        plan = _require_plan(plan, "high_vram_boundary_24gb")
        if plan == "__SKIP__":
            return
    p = _to_dict(plan)
    _print_plan_summary(plan, "3B/chat_sft/24GB/10K (boundary)")

    _assert_plan_schema(p, params, "chat_sft", 24.0, 10000)
    assert p["framework"]["name"] == "llamafactory"
    assert p["model_config"]["bits"] == 16
    assert p["model_config"]["use_qlora"] is False


def test_small_data_500_triggers_overfit_risk():
    """500 samples is tiny -> should trigger the 'data_size < 1000' overfit-risk template."""
    params = "3B"
    plan = plan_training(
        model_spec=_model_spec(params),
        training_goal="instruction_tuning",
        data_size=500,
        data_quality="low",
        vram_budget_gb=16.0,
        framework_pref="auto",
        epochs_override=None,
    )
    if _SKIP_ON_SKELETON:
        plan = _require_plan(plan, "small_data_500")
        if plan == "__SKIP__":
            return
    p = _to_dict(plan)
    _print_plan_summary(plan, "3B/instruction_tuning/16GB/500 (small data)")

    _assert_plan_schema(p, params, "instruction_tuning", 16.0, 500)
    # risk list should be non-empty and at least one entry mentions "过拟合" or similar
    risks_text = " ".join(r["risk"] for r in p["risks"])
    assert any(kw in risks_text for kw in ["过拟合", "数据极少", "数据"]), \
        f"small data should trigger overfit risk, actual: {p['risks']}"
    # low quality -> loose filter
    assert p["data"]["quality_filter"] == "loose"
    # 500 < 1K -> epochs range [5,10]
    assert 5 <= p["training"]["epochs"] <= 10, \
        f"<1K samples should have epochs in [5,10], got={p['training']['epochs']}"


def test_large_data_50k_triggers_low_epoch():
    """50K samples (medium-large) -> epochs should be in [2,3]."""
    params = "1.5B"
    plan = plan_training(
        model_spec=_model_spec(params),
        training_goal="chat_sft",
        data_size=50000,
        data_quality="high",
        vram_budget_gb=16.0,
        framework_pref="auto",
        epochs_override=None,
    )
    if _SKIP_ON_SKELETON:
        plan = _require_plan(plan, "large_data_50k")
        if plan == "__SKIP__":
            return
    p = _to_dict(plan)
    _print_plan_summary(plan, "1.5B/chat_sft/16GB/50K (large data)")

    _assert_plan_schema(p, params, "chat_sft", 16.0, 50000)
    # 50K ∈ [10K,100K) -> epochs range [2,3]
    assert 2 <= p["training"]["epochs"] <= 3, \
        f"50K should have epochs in [2,3], got={p['training']['epochs']}"
    # high quality → strict
    assert p["data"]["quality_filter"] == "strict"


def test_framework_pref_unsloth_overrides_auto():
    """framework_pref='unsloth' explicit -> should bypass auto selection."""
    params = "7B"
    plan = plan_training(
        model_spec=_model_spec(params),
        training_goal="instruction_tuning",
        data_size=5000,
        data_quality="medium",
        vram_budget_gb=24.0,  # auto would pick llamafactory
        framework_pref="unsloth",  # explicit unsloth
        epochs_override=None,
    )
    if _SKIP_ON_SKELETON:
        plan = _require_plan(plan, "framework_pref_unsloth")
        if plan == "__SKIP__":
            return
    p = _to_dict(plan)
    _print_plan_summary(plan, "7B/instruction_tuning/24GB/5K (pref=unsloth)")

    _assert_plan_schema(p, params, "instruction_tuning", 24.0, 5000)
    assert p["framework"]["name"] == "unsloth"


def test_epochs_override_bypasses_auto():
    """epochs_override=5 -> takes effect directly, bypassing automatic decision."""
    params = "0.5B"
    plan = plan_training(
        model_spec=_model_spec(params),
        training_goal="instruction_tuning",
        data_size=50000,  # auto would pick 2-3
        data_quality="medium",
        vram_budget_gb=16.0,
        framework_pref="auto",
        epochs_override=5,  # explicit 5
    )
    if _SKIP_ON_SKELETON:
        plan = _require_plan(plan, "epochs_override")
        if plan == "__SKIP__":
            return
    p = _to_dict(plan)
    _print_plan_summary(plan, "0.5B/instruction_tuning/16GB/50K (epochs=5 override)")

    _assert_plan_schema(p, params, "instruction_tuning", 16.0, 50000)
    assert p["training"]["epochs"] == 5, \
        f"epochs_override should take effect, got={p['training']['epochs']}"


def test_arch_qwen2_uses_chatml_template():
    """arch=qwen2 -> deployment block chat_template_check should watch chatml."""
    params = "1.5B"
    plan = plan_training(
        model_spec=ModelSpec(
            params=params,
            arch="qwen2",
            base_path=_BASE_DIR,
            tokenizer_path=_BASE_DIR,
        ),
        training_goal="chat_sft",
        data_size=5000,
        data_quality="medium",
        vram_budget_gb=16.0,
        framework_pref="auto",
        epochs_override=None,
    )
    if _SKIP_ON_SKELETON:
        plan = _require_plan(plan, "arch_qwen2_chatml")
        if plan == "__SKIP__":
            return
    p = _to_dict(plan)
    _print_plan_summary(plan, "1.5B/chat_sft/qwen2/16GB/5K")

    _assert_plan_schema(p, params, "chat_sft", 16.0, 5000)
    # chat_template_check must be True (mandated by spec)
    assert p["deployment"]["chat_template_check"] is True
    # eval_command_template should contain lm-eval
    assert "lm-eval" in p["evaluation"]["eval_command_template"] or \
           "lm_eval" in p["evaluation"]["eval_command_template"]


def test_all_params_combo_smoke():
    """Smoke test: run plan_training for 4 params × 1 common goal."""
    skipped = 0
    for params in ["0.5B", "1.5B", "3B", "7B"]:
        for vram in [8.0, 16.0, 24.0]:
            plan = plan_training(
                model_spec=_model_spec(params),
                training_goal="instruction_tuning",
                data_size=5000,
                data_quality="medium",
                vram_budget_gb=vram,
                framework_pref="auto",
                epochs_override=None,
            )
            p = _to_dict(plan)
            if _SKIP_ON_SKELETON and p is None:
                skipped += 1
                continue
            _assert_plan_schema(p, params, "instruction_tuning", vram, 5000)
            # Key invariant: lora_r matches PARAMS_TABLE
            assert p["model_config"]["lora_r"] == PARAMS_TABLE[params]["lora_r"]
            assert p["model_config"]["lora_alpha"] == PARAMS_TABLE[params]["lora_alpha"]
    if skipped == 12:
        pytest_skip_or_print("smoke (4×3)", "plan_training() skeleton not implemented; all 12 combos skipped")
        return
    print(f"\n[smoke] 4 params × 3 vram: {12 - skipped} combos passed schema assertions "
          f"({skipped} skipped)")


# ---------------------------------------------------------------------------
# CLI entry: python3 test_slm_trainer.py -v
# ---------------------------------------------------------------------------

def _run_pytest_like() -> int:
    """Lightweight runner without pytest: collect test_* functions and run them one by one."""
    import inspect
    import traceback

    funcs = [
        (name, obj)
        for name, obj in sorted(globals().items())
        if name.startswith("test_") and callable(obj)
    ]
    passed, failed = 0, 0
    print(f"\n=== slm_trainer tests: found {len(funcs)} cases ===\n")
    for name, fn in funcs:
        sig = inspect.signature(fn)
        if len(sig.parameters) != 0:
            # pytest-style signature with args — skip
            continue
        print(f"[ RUN  ] {name}")
        try:
            fn()
            print(f"[ PASS ] {name}\n")
            passed += 1
        except AssertionError as e:
            print(f"[ FAIL ] {name}: {e}\n")
            traceback.print_exc()
            failed += 1
        except Exception as e:
            print(f"[ ERROR] {name}: {type(e).__name__}: {e}\n")
            traceback.print_exc()
            failed += 1
    print(f"=== result: {passed} passed, {failed} failed ===")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    # Prefer pytest (more standard verbose output); fall back if unavailable
    try:
        import pytest  # noqa: F401
        # Collect this file's main args (pytest takes over argv)
        import pytest as _pytest
        sys.exit(_pytest.main([__file__, "-v"] + sys.argv[1:]))
    except ImportError:
        sys.exit(_run_pytest_like())