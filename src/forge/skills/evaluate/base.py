"""evaluate.base — shared foundation layer

Responsibilities:
  - Common constants: DEFAULT_BASE / _BASE_MODEL_TYPE_FALLBACK / TOPIC_DRIFT_KW / NARRATIVE_KW
  - Scoring functions: topic_drift_score / narrative_score (used by lm_eval_runner.run_eval)
  - Adapter detection / defensive fallback: _ensure_adapter_model_type /
    _strip_peft_model_type / _looks_like_lora_adapter
  - Key normalization utilities: _camel_to_snake + _PUBAUDIT_KEY_ALIASES +
    _normalize_pubaudit_keys (reused by custom_benchmark._extract_pubaudit_json)
  - Data contracts: Checkpoint / EvalResult dataclasses
  - Shared helper: _update_persistent_state_evaluation (writes back best_score /
    last_evaluation_* to persistent_state.json after evaluation; reused by
    regression.execute() and custom_benchmark._pubaudit_l1_run())

Does not depend on other submodules of this package — the lowest layer of the
evaluation subsystem.
"""

from __future__ import annotations
import json
import os
import re
import time
from dataclasses import dataclass, field, asdict
from typing import Any, Optional

# ── Optional metric imports (shared by lm_eval_runner / custom_benchmark / regression) ──
# All three metrics submodules are best-effort; missing packages don't block the main flow.
try:
    from forge.skills.metrics.drama_l1 import evaluate_text as drama_l1_eval
    from forge.skills.metrics.drama_l1 import append_metrics as _append_metrics
except ImportError:
    drama_l1_eval = None
    _append_metrics = None

try:
    from forge.skills.metrics.drama_l2 import evaluate_with_llm as drama_l2_eval
except ImportError:
    drama_l2_eval = None

try:
    from forge.skills.metrics.pubaudit_eval import evaluate as pubaudit_l1_eval
except ImportError:
    pubaudit_l1_eval = None

# ── Common constants ──
DEFAULT_BASE = os.path.expanduser(
    '~/.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/'
    '7ae557604adf67be50417f59c2c2f167def9a775'
)

TOPIC_DRIFT_KW = ['A.', 'B.', 'C.', 'D.', 'ABCD', '答案是', '选项', '解析',
                  '下列', '考卷', '判断题', '选择题']
NARRATIVE_KW = ['我', '他', '她', '说', '走', '看', '想', '听', '来', '去', '在', '里']


# ── Scoring functions ──
def topic_drift_score(text: str) -> int:
    """Topic-drift keyword hit count — high when drifting into the
    multiple-choice / answer / explanation register."""
    return sum(1 for p in TOPIC_DRIFT_KW if p in text)


def narrative_score(text: str) -> int:
    """Narrative keyword hit count — high for story register (first 200 chars)."""
    head = text[:200]
    return sum(1 for k in NARRATIVE_KW if k in head)


# ── Data contracts ──
@dataclass
class Checkpoint:
    """Structured description of the checkpoint being evaluated.

    Fields:
      path:         checkpoint root directory
      run_id:       training run identifier
      task_id:      task identifier ("pubaudit" / "drama_l1" etc)
      metrics:      checkpoint's own metrics (dataset_hash / mlflow_run_id etc)
      adapter:      resolved model directory
      adapter_kind: "lora" | "full"
    """
    path: str
    run_id: Optional[str] = None
    task_id: Optional[str] = None
    metrics: dict = field(default_factory=dict)
    adapter: Optional[str] = None
    adapter_kind: Optional[str] = None

    @classmethod
    def from_dict(cls, d: dict) -> "Checkpoint":
        """Build a Checkpoint from a plain dict."""
        return cls(
            path=d.get("path", ""),
            run_id=d.get("run_id"),
            task_id=d.get("task_id"),
            metrics=dict(d.get("metrics") or {}),
        )


@dataclass
class EvalResult:
    """Structured evaluation result.

    Fields:
      ok:        whether the evaluation succeeded
      level:     "L1" (keywords/rules) | "L2" (LLM-as-judge)
      score:     primary metric
      passed:    whether the threshold passed (decide uses score >= goal_threshold)
      metrics:   full metric dict
      details:   details (eval_json path / ckpt path / adapter path / per_sample)
      warnings:  non-fatal warning list
    """
    ok: bool = True
    level: str = "L1"
    score: float = 0.0
    passed: bool = False
    metrics: dict = field(default_factory=dict)
    details: dict = field(default_factory=dict)
    warnings: list = field(default_factory=list)

    def to_dict(self) -> dict:
        """Serialize the result dataclass into a plain dict."""
        return asdict(self)

    def merge_warning(self, msg: str) -> None:
        """Append a warning message once (deduplicated)."""
        if msg and msg not in self.warnings:
            self.warnings.append(msg)


# ── Adapter defensive fallback ──
# HF Hub model name -> model_type fallback table. When the adapter's
# base_model_name_or_path is a Hub path (not local), os.path.isdir fails ->
# infer model_type from this table directly, so upstream doesn't hit
# "Unrecognized model" errors.
_BASE_MODEL_TYPE_FALLBACK = {
    # Qwen family
    "Qwen/Qwen2.5-0.5B-Instruct": "qwen2",
    "Qwen/Qwen2.5-0.5B": "qwen2",
    "Qwen/Qwen2.5-1.5B-Instruct": "qwen2",
    "Qwen/Qwen2.5-1.5B": "qwen2",
    "Qwen/Qwen2.5-3B-Instruct": "qwen2",
    "Qwen/Qwen2.5-3B": "qwen2",
    "Qwen/Qwen2.5-7B-Instruct": "qwen2",
    "Qwen/Qwen2.5-7B": "qwen2",
    "Qwen/Qwen2.5-14B-Instruct": "qwen2",
    "Qwen/Qwen2.5-14B": "qwen2",
    "Qwen/Qwen2.5-32B-Instruct": "qwen2",
    "Qwen/Qwen2.5-32B": "qwen2",
    "Qwen/Qwen2.5-72B-Instruct": "qwen2",
    "Qwen/Qwen2.5-72B": "qwen2",
    "Qwen/Qwen2-VL-2B-Instruct": "qwen2_vl",
    "Qwen/Qwen2-VL-7B-Instruct": "qwen2_vl",
    "Qwen/Qwen2-Audio-7B-Instruct": "qwen2_audio",
    "Qwen/Qwen2.5-Math-1.5B-Instruct": "qwen2",
    "Qwen/Qwen2.5-Math-7B-Instruct": "qwen2",
    "Qwen/Qwen2.5-Coder-1.5B-Instruct": "qwen2",
    "Qwen/Qwen2.5-Coder-7B-Instruct": "qwen2",
    # Llama family
    "meta-llama/Llama-2-7b-hf": "llama",
    "meta-llama/Llama-2-13b-hf": "llama",
    "meta-llama/Llama-3-8B": "llama",
    "meta-llama/Llama-3-70B": "llama",
    "meta-llama/Meta-Llama-3-8B-Instruct": "llama",
    "meta-llama/Meta-Llama-3-70B-Instruct": "llama",
    # Mistral family
    "mistralai/Mistral-7B-v0.1": "mistral",
    "mistralai/Mistral-7B-Instruct-v0.2": "mistral",
    "mistralai/Mistral-7B-Instruct-v0.3": "mistral",
    "mistralai/Mixtral-8x7B-v0.1": "mixtral",
    # Gemma family
    "google/gemma-2b": "gemma",
    "google/gemma-7b": "gemma",
    "google/gemma-2-2b": "gemma2",
    "google/gemma-2-9b": "gemma2",
    # Phi family
    "microsoft/phi-2": "phi",
    "microsoft/phi-3-mini-4k-instruct": "phi3",
    "microsoft/Phi-3-mini-4k-instruct": "phi3",
}


def _ensure_adapter_model_type(adapter_path: str) -> str | None:
    """Defensive fallback: write model_type into the LoRA adapter so any
    transformers load succeeds.

    Spec27b/c/d + Spec28 combined: the PEFT domain does not carry model_type in
    adapter_config.json (it conflicts with base.model_type validation), but a
    complete config.json is written (transformers.AutoConfig fallback). The old
    model_type key is actively popped.
    """
    _acfg = os.path.join(adapter_path, "adapter_config.json")
    if not os.path.isfile(_acfg):
        return None
    try:
        with open(_acfg, encoding="utf-8") as _f:
            _cfg = json.load(_f)
    except Exception:
        return None
    _base = _cfg.get("base_model_name_or_path")
    if not _base:
        return None

    # Spec28 (a): actively pop adapter_config.json.model_type (PEFT domain shouldn't have it).
    if "model_type" in _cfg:
        _existing_mt = _cfg.pop("model_type")
        try:
            with open(_acfg, "w", encoding="utf-8") as _f:
                json.dump(_cfg, _f, indent=2, ensure_ascii=False)
            print(f"[evaluate] Spec28: stripped model_type={_existing_mt!r} from "
                  f"{adapter_path}/adapter_config.json (PEFT domain shouldn't have model_type)",
                  flush=True)
        except Exception:
            pass

    # Resolve model_type (from base config or the fallback table)
    _mt = None
    _bdata = None
    if os.path.isdir(_base):
        _bcfg = os.path.join(_base, "config.json")
        if os.path.isfile(_bcfg):
            try:
                with open(_bcfg, encoding="utf-8") as _f:
                    _bdata = json.load(_f)
                _mt = _bdata.get("model_type")
            except Exception:
                _mt = None
    else:
        _base_norm = _base.rstrip("/")
        _mt = _BASE_MODEL_TYPE_FALLBACK.get(_base_norm)
        if _mt is None:
            _low = _base_norm.lower()
            if "qwen2" in _low:
                _mt = "qwen2"
            elif "llama-3" in _low or "llama3" in _low:
                _mt = "llama"
            elif "llama-2" in _low or "llama2" in _low:
                _mt = "llama"
            elif "mistral" in _low:
                _mt = "mistral"
            elif "mixtral" in _low:
                _mt = "mixtral"
            elif "gemma-2" in _low:
                _mt = "gemma2"
            elif "gemma" in _low:
                _mt = "gemma"
            elif "phi-3" in _low or "phi3" in _low:
                _mt = "phi3"
            elif "phi" in _low:
                _mt = "phi"
    if not _mt:
        return None

    # Spec28 (b): write config.json (transformers.AutoConfig fallback).
    _ccfg = os.path.join(adapter_path, "config.json")
    if not os.path.isfile(_ccfg):
        try:
            _cdata = {}
            if _bdata:
                _cdata = dict(_bdata)
            else:
                _arch = {
                    "qwen2": "Qwen2ForCausalLM",
                    "qwen2_vl": "Qwen2VLForConditionalGeneration",
                    "qwen2_audio": "Qwen2AudioForConditionalGeneration",
                    "llama": "LlamaForCausalLM",
                    "mistral": "MistralForCausalLM",
                    "mixtral": "MixtralForCausalLM",
                    "gemma": "GemmaForCausalLM",
                    "gemma2": "Gemma2ForCausalLM",
                    "phi": "PhiForCausalLM",
                    "phi3": "Phi3ForCausalLM",
                }.get(_mt, "LlamaForCausalLM")
                _cdata["architectures"] = [_arch]
                _cdata["model_type"] = _mt
            _cdata["model_type"] = _mt
            _cdata["_is_lora_adapter"] = True
            _cdata["_base_model_path"] = _base
            with open(_ccfg, "w", encoding="utf-8") as _f:
                json.dump(_cdata, _f, indent=2, ensure_ascii=False)
            print(f"[evaluate] wrote config.json (lora marker) into "
                  f"{adapter_path}/config.json", flush=True)
        except Exception as _e:
            print(f"[evaluate] WARN: failed to write config.json: {_e}", flush=True)

    return _mt


def _strip_peft_model_type(adapter_path: str) -> None:
    """Before PeftModel.from_pretrained, pop the model_type field from
    adapter_config.json (model_type belongs to the base model, not PEFT).

    Double insurance:
      (a) `_ensure_adapter_model_type` doesn't write adapter_config.json.model_type (and pops it)
      (b) this function pops it again before loading (defends against external script injection)
    """
    _acfg = os.path.join(adapter_path, "adapter_config.json")
    if not os.path.isfile(_acfg):
        return
    try:
        with open(_acfg, encoding="utf-8") as _f:
            _cfg = json.load(_f)
    except Exception:
        return
    if "model_type" not in _cfg:
        return
    _existing_mt = _cfg.pop("model_type")
    try:
        with open(_acfg, "w", encoding="utf-8") as _f:
            json.dump(_cfg, _f, indent=2, ensure_ascii=False)
        print(f"[evaluate] _strip_peft_model_type: popped model_type={_existing_mt!r} "
              f"from {adapter_path}/adapter_config.json", flush=True)
    except Exception as _e:
        print(f"[evaluate] WARN: _strip_peft_model_type write-back failed: {_e}",
              flush=True)


def _looks_like_lora_adapter(path: str) -> bool:
    """Detect whether path is a PEFT LoRA adapter directory.

    LoRA adapter characteristics (any one matches):
      - has adapter_config.json + adapter_model.safetensors
        and no full model.safetensors / pytorch_model.bin
      - config.json carries an _is_lora_adapter=true marker

    Feeding such a directory directly to AutoModelForCausalLM.from_pretrained
    raises "Unrecognized model ... Should have a `model_type` key in its
    config.json" — hence this detector.
    """
    if not os.path.isdir(path):
        return False
    has_acfg = os.path.isfile(os.path.join(path, "adapter_config.json"))
    has_amodel = os.path.isfile(os.path.join(path, "adapter_model.safetensors"))
    has_full_model = (
        os.path.isfile(os.path.join(path, "model.safetensors"))
        or os.path.isfile(os.path.join(path, "pytorch_model.bin"))
    )

    # Marker detection
    has_cfg = os.path.isfile(os.path.join(path, "config.json"))
    if has_cfg and not has_full_model:
        try:
            with open(os.path.join(path, "config.json"), encoding="utf-8") as _f:
                _cd = json.load(_f)
            if _cd.get("_is_lora_adapter") is True:
                return True
        except Exception:
            pass

    return has_acfg and has_amodel and not has_full_model


# ── Key normalization utilities (reused by custom_benchmark._extract_pubaudit_json) ──
def _camel_to_snake(name: str) -> str:
    """chainOfThought -> chain_of_thought. Already-lowercase names pass through."""
    if not name:
        return name
    return re.sub(r"(?<!^)(?=[A-Z])", "_", name).lower()


# Known spelling drift / synonym mapping (key -> normalized canonical key)
# Promoted from _extract_pubaudit_json to base so the key-normalization utility
# is shared across the evaluation subsystem.
_PUBAUDIT_KEY_ALIASES = {
    # chain_of_thought family
    "chainofthought": "chain_of_thought",
    "chain_of_thinking": "chain_of_thought",
    "chain_of_thougth": "chain_of_thought",
    "chain_of_thoght": "chain_of_thought",
    "chain_of_thougths": "chain_of_thought",
    "chainofthinking": "chain_of_thought",
    "cot": "chain_of_thought",
    "thinking": "chain_of_thought",
    "reasoning": "chain_of_thought",
    # CoT 5 sections
    "literal_meaning": "literal_meaning",
    "literal_meaing": "literal_meaning",
    "literal_mean": "literal_meaning",
    "potential_intent": "potential_intent",
    "potentail_intent": "potential_intent",
    "potentialintent": "potential_intent",
    "intent_potential": "potential_intent",
    "potential_intention": "potential_intent",
    "intent": "potential_intent",
    "regulation_match": "regulation_match",
    "regulation_macth": "regulation_match",
    "regulationmatch": "regulation_match",
    "regulatory_alignment": "regulation_match",
    "context_regulations": "regulation_match",
    "judgment_argument": "judgment_argument",
    "judgment_argment": "judgment_argument",
    "judgmentargument": "judgment_argument",
    "judgement_argument": "judgment_argument",
    "argument_analysis": "judgment_argument",
    "logic_judgment": "judgment_argument",
    "argument": "judgment_argument",
    "confidence_reasoning": "confidence_reasoning",
    "confidance": "confidence_reasoning",
    "confidencereasoning": "confidence_reasoning",
    "confidence_reason": "confidence_reasoning",
    "safety_confidence": "confidence_reasoning",
    # Top-level fields
    "risk_tag": "risk_tag",
    "risg_tag": "risk_tag",
    "risktag": "risk_tag",
    "tag": "risk_tag",
    "risk": "risk_tag",
    "legal_regulation": "legal_regulation",
    "legal_regulations": "legal_regulation",
    "legalregulation": "legal_regulation",
    "regulation": "legal_regulation",
    "recommendation": "recommendation",
    "recommendations": "recommendation",
    "recommenedation": "recommendation",
    "action": "recommendation",
    "decision": "recommendation",
    "confidence": "confidence",
    "confidance_score": "confidence",
    "conf": "confidence",
    "evidence_quote": "evidence_quote",
    "evidencequote": "evidence_quote",
    "quote": "evidence_quote",
    "evidence": "evidence_quote",
    # Top-level schema fields
    "total_issues": "total_issues",
    "total_problems": "total_issues",
    "issue_count": "total_issues",
    "overall_risk_level": "overall_risk_level",
    "overall_risk": "overall_risk_level",
    "risk_level": "overall_risk_level",
    "issues": "issues",
    "problems": "issues",
    # issues[] fields
    "analysis_notes": "analysis_notes",
    "notes": "analysis_notes",
    "location": "location",
    "start_char": "start_char",
    "end_char": "end_char",
}


def _normalize_pubaudit_keys(obj):
    """Recursive normalization: spelling-drift mapping -> snake_case -> known
    synonyms -> recursive dict/list."""
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            if not isinstance(k, str):
                out[k] = _normalize_pubaudit_keys(v)
                continue
            # 1. Canonical form: spaces / hyphens / camelCase -> snake_case
            k_norm = k.strip().replace(" ", "_").replace("-", "_")
            k_norm = _camel_to_snake(k_norm)
            # 1.5 Collapse duplicate underscores: the model occasionally writes risk_tag as risk__tag
            k_norm = re.sub(r"_+", "_", k_norm)
            # 2. Known spelling drift / synonym mapping
            k_final = _PUBAUDIT_KEY_ALIASES.get(k_norm, k_norm)
            out[k_final] = _normalize_pubaudit_keys(v)
        return out
    if isinstance(obj, list):
        return [_normalize_pubaudit_keys(x) for x in obj]
    return obj


# ── Shared helper: persistent_state write-back ──
def _update_persistent_state_evaluation(
    run_id: str,
    score: Any,
    metric_name: str | None = None,
) -> str | None:
    """After a successful evaluation, write last_evaluation_* back to
    persistent_state so diagnose._check_unevaluated_ckpt recognizes "this ckpt
    has been evaluated" and no longer triggers the evaluate fallback.

    Consistent with decide._make_state_update: if the new score > the old
    best_score, update best_score. Persistence failure must not affect the
    evaluate return value (silent skip).

    Args:
        run_id:      run_id of the evaluated checkpoint
        score:       new evaluation score
        metric_name: primary metric name (stored as last_evaluation_metric)
    Returns:
        warning string (on write failure) or None (success)
    """
    try:
        _ps_path = os.path.expanduser("~/.forge/persistent_state.json")
        if not os.path.isfile(_ps_path):
            return None
        with open(_ps_path, "r", encoding="utf-8") as _pf:
            _ps = json.loads(_pf.read())
        _prev_best = _ps.get("best_score") or 0.0
        _new_score = score
        _ps["last_evaluation_ts"] = time.time()
        _ps["last_evaluation_run_id"] = run_id
        _ps["last_evaluation_score"] = _new_score
        if metric_name:
            _ps["last_evaluation_metric"] = metric_name
        try:
            if _new_score is not None and float(_new_score) > float(_prev_best):
                _ps["best_score"] = float(_new_score)
                _ps["previous_score"] = float(_new_score)
                _ps["current_checkpoint_id"] = run_id
        except Exception:
            pass
        _tmp = _ps_path + ".tmp"
        with open(_tmp, "w", encoding="utf-8") as _wf:
            _wf.write(json.dumps(_ps, ensure_ascii=False, indent=2))
        os.replace(_tmp, _ps_path)
        return None
    except Exception as _pe:
        return f"last_evaluation_ts write failed: {_pe}"