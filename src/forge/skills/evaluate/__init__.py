"""evaluate package — split layout of the Forge evaluation pipeline.

Modules:
  - base              : score functions, adapter detection, key normalization,
                        persistent-state helper, data contracts
  - lm_eval_runner    : lm-eval inference + multi-model comparison + CLI entry
  - custom_benchmark  : Forge-specific publication-audit (pubaudit) evaluation pipeline
  - regression        : execute() P3 contract + regression detection + score aggregation

Public API (compatible with the old evaluate.py callers):
  Evaluation entry:
    - execute(checkpoint_dict, session_state, level, task_id) -> dict
  CLI:
    - python3 -m skills.evaluate --adapter X --output Y
  Loading chain:
    - load_base / load_with_adapter / load_full_model
    - gen(model, tok, prompt) -> str
  Adapter detection:
    - _looks_like_lora_adapter
    - _ensure_adapter_model_type
    - _strip_peft_model_type
  Scoring (used by run_eval):
    - topic_drift_score / narrative_score
  pubaudit internal helpers (for tests):
    - _extract_pubaudit_json / _normalize_pubaudit_keys / _PUBAUDIT_KEY_ALIASES
    - _pubaudit_l1_run / _log_pubaudit_mlflow
"""

from __future__ import annotations

# -- Public API re-exports --
# Evaluation entry (P3 contract)
from .regression import execute

# lm_eval loading chain + inference + multi-model comparison + CLI
from .lm_eval_runner import (
    load_base,
    load_with_adapter,
    load_full_model,
    gen,
    run_eval,
    main,
    PROMPT_BANK,
    # ML library symbols — fallback for test scripts' patch.object (they live in
    # lm_eval_runner after the split; tests expect them on ev.*, re-export for 100% compat)
    AutoModelForCausalLM,
    AutoTokenizer,
    PeftModel,
)

# base: scoring / adapter detection
from .base import (
    topic_drift_score,
    narrative_score,
    _looks_like_lora_adapter,
    _ensure_adapter_model_type,
    _strip_peft_model_type,
    _camel_to_snake,
    _normalize_pubaudit_keys,
    _PUBAUDIT_KEY_ALIASES,
    Checkpoint,
    EvalResult,
)

# custom_benchmark: pubaudit internal helpers (for tests / scripts/)
from .custom_benchmark import (
    _extract_pubaudit_json,
    _pubaudit_l1_run,
    _log_pubaudit_mlflow,
    _attach_multi_judge,
    _summarize_pubaudit_metrics,
)

# base: shared helpers (for tests / scripts/)
from .base import (
    _update_persistent_state_evaluation,
    _BASE_MODEL_TYPE_FALLBACK,
    DEFAULT_BASE,
)


__all__ = [
    # Evaluation entry
    "execute",
    # Loading chain + inference
    "load_base", "load_with_adapter", "load_full_model", "gen",
    # ML library symbols (patch.object fallback for tests)
    "AutoModelForCausalLM", "AutoTokenizer", "PeftModel",
    # Multi-model comparison
    "run_eval", "main", "PROMPT_BANK",
    # Scoring / adapter detection
    "topic_drift_score", "narrative_score",
    "_looks_like_lora_adapter", "_ensure_adapter_model_type",
    "_strip_peft_model_type", "_BASE_MODEL_TYPE_FALLBACK", "DEFAULT_BASE",
    # Key normalization
    "_camel_to_snake", "_normalize_pubaudit_keys", "_PUBAUDIT_KEY_ALIASES",
    # Data contracts
    "Checkpoint", "EvalResult",
    # Shared helpers
    "_update_persistent_state_evaluation",
    # pubaudit internals
    "_extract_pubaudit_json", "_pubaudit_l1_run", "_log_pubaudit_mlflow",
    "_attach_multi_judge", "_summarize_pubaudit_metrics",
]


__version__ = "2.0.0-split"