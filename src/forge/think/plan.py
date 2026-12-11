"""
think/plan.py — training plan generation

Calls gpu_advisor.recommend_training_config + integrates diagnosis/experience/data/goal,
generates final training plan dict.

Input contract:
  status: sense phase full snapshot (status["gpu"], status["data"], status["model"], ...)
  goal:   senses/goal.run_all() output (or equivalent dict, contains goal_id, targets, trend, gap_weighted)
  diagnosis: think/diagnose output (suggested_action, findings, overall_status)
  experience: think/experience.search_experience returned similar history list (can be empty)

Output contract:
  {
    "feasible_models": [str],
    "recommended": {
      "base_model", "quantization", "lora_r", "alpha",
      "batch_size", "grad_accum", "max_len",
      "max_steps",
      "lr",
      "estimated_vram_gb", "estimated_time_hr", "risk_level",
      "warm_start": bool,           # whether adjusted based on historical experience
      "similar_runs": [run_id],     # referenced similar runs
    },
    "alternatives": [{...}],
    "warnings": [str],
    "feasible": bool,               # whether recommended config is executable (main contract field)
    "block_reason": None|str,       # reason when infeasible
    "_profile_used": str,
    "_source": "plan_training",
  }

Iron rules:
  #1 Any unexpected exception -> top-level try/except -> return feasible=False + warnings=[crash reason]
  #3 Must have act closure — even if plan is infeasible, return block_reason for caller decision
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

# Prefer gpu_advisor from same directory; if unavailable, degrade to pure rules
try:
    from forge.think.gpu_advisor import recommend_training_config as _recommend  # type: ignore
except Exception:  # noqa: BLE001
    try:
        from gpu_advisor import recommend_training_config as _recommend  # type: ignore
    except Exception:
        _recommend = None  # type: ignore

# slm_trainer handles main training plan; fallback to GPU advisor on import failure.
try:
    from forge.skills.slm_trainer.slm_trainer import plan_training as _slm_plan_training  # type: ignore
except Exception:  # noqa: BLE001
    _slm_plan_training = None  # type: ignore

# ----------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------

# Minimum data volume to trigger training (PRD §3.3 train skill.precondition)
# 0.5B model initial baseline training: 180 medium samples sufficient
# (original 500 threshold + data probe only reporting new_count caused training to never trigger)
MIN_DATA_THRESHOLD = 50

# LoRA r adjustment range
_LORA_R_MIN = 4
_LORA_R_MAX = 256

# Learning rate experience range (commonly used for QLoRA)
_LR_FLOOR = 1e-6
_LR_CEILING = 5e-3
_LR_DEFAULT = 2e-4

# max_steps experience value (steps needed for ~1 epoch, assuming effective batch = batch * grad_accum)
_STEPS_PER_K_SAMPLES = 4   # 1000 samples ~ 4 step (effective batch ~ 250)
_DEFAULT_MAX_STEPS = 1000
_MAX_STEPS_CEILING = 8000   # avoid training too long at once
# ── Hard floor guard ──
_HARD_FLOOR_EPOCHS   = 1     # epochs lower bound (0 = no training)
_HARD_FLOOR_MAX_LEN  = 512   # seq_len lower bound (goal requires 1024+, this is just fallback)
_HARD_FLOOR_LR       = 1e-5  # lr lower bound (below this QLoRA won't converge)
_HARD_FLOOR_MAX_STEPS = 50   # max_steps lower bound (at least run one eval)


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------

def _safe_num(x: Any, default: float = 0.0) -> float:
    """Convert x to float, return default on failure."""
    if x is None:
        return default
    try:
        return float(x)
    except (TypeError, ValueError):
        return default


def _safe_int(x: Any, default: int = 0) -> int:
    """Convert x to int, return default on failure."""
    if x is None:
        return default
    try:
        return int(x)
    except (TypeError, ValueError):
        return default


def _clamp(v: float, lo: float, hi: float) -> float:
    """Clamp value to [lo, hi] range."""
    return max(lo, min(hi, v))


def _extract_data_size(status: Dict[str, Any]) -> int:
    """Read data volume from status["data"] probe.

    Prefers total_count (total available data), fallback new_count (24h new), finally 0.
    """
    if not isinstance(status, dict):
        return 0
    data = status.get("data") or {}
    if not isinstance(data, dict):
        return 0
    # Prefer total_count (total data volume)
    total_count = data.get("total_count")
    if isinstance(total_count, (int, float)) and total_count > 0:
        return _safe_int(total_count, 0)
    # Fallback: compatible with dataset_size / count / total aliases
    for k in ("dataset_size", "count", "total"):
        v = data.get(k)
        if isinstance(v, (int, float)) and v > 0:
            return _safe_int(v, 0)
    # Final fallback: new_count (24h new)
    new_count = _safe_int(data.get("new_count"), 0)
    return new_count


def _extract_quality_score(status: Dict[str, Any]) -> Optional[float]:
    """Estimate composite quality score 0-1 from status["data"].quality_distribution.

    Formula: high ratio * 1.0 + medium * 0.5 + low * 0.0 (normalized).
    Returns None if unavailable.
    """
    if not isinstance(status, dict):
        return None
    data = status.get("data") or {}
    if not isinstance(data, dict):
        return None
    qd = data.get("quality_distribution") or {}
    if not isinstance(qd, dict):
        return None
    try:
        h = _safe_int(qd.get("high"), 0)
        m = _safe_int(qd.get("medium"), 0)
        l = _safe_int(qd.get("low"), 0)
    except Exception:
        return None
    total = h + m + l
    if total <= 0:
        return None
    return (h * 1.0 + m * 0.5 + l * 0.0) / total


def _extract_base_model(status: Dict[str, Any]) -> Optional[str]:
    """Read current base_model_id from status["model"] probe."""
    if not isinstance(status, dict):
        return None
    model = status.get("model") or {}
    if not isinstance(model, dict):
        return None
    # production_model format: "yingxin:qwen3-8b-v10" -> take part after colon
    pm = model.get("production_model") or model.get("base_model_id")
    if isinstance(pm, str) and pm:
        return pm.split(":", 1)[-1] if ":" in pm else pm
    return None


def _extract_max_seq_len(status: Dict[str, Any]) -> Optional[int]:
    """Read max_seq_len from status["model"] probe."""
    if not isinstance(status, dict):
        return None
    model = status.get("model") or {}
    if not isinstance(model, dict):
        return None
    return model.get("max_seq_len") if isinstance(model.get("max_seq_len"), int) else None


def _extract_target_metric_value(goal: Dict[str, Any]) -> Optional[float]:
    """Find primary target current value from goal.targets.

    goal format: {targets: {sfbt_compliance: {current, target}}, trend, ...}
    """
    if not isinstance(goal, dict):
        return None
    targets = goal.get("targets") or {}
    if not isinstance(targets, dict) or not targets:
        return None
    # Prefer gap_weighted (composite target), otherwise first target with current
    gw = goal.get("gap_weighted")
    if isinstance(gw, (int, float)):
        return float(gw)
    for spec in targets.values():
        if isinstance(spec, dict) and isinstance(spec.get("current"), (int, float)):
            return float(spec["current"])
    return None


def _build_goal_dict(status: Dict[str, Any],
                     goal: Dict[str, Any]) -> Dict[str, Any]:
    """Build goal shape for gpu_advisor: {targets, training}."""
    targets: Dict[str, Any] = {}
    if isinstance(goal, dict):
        raw_targets = goal.get("targets") or {}
        if isinstance(raw_targets, dict):
            for k, v in raw_targets.items():
                if not isinstance(v, dict):
                    continue
                entry: Dict[str, Any] = {}
                if "target" in v and isinstance(v["target"], (int, float)):
                    entry["target"] = float(v["target"])
                if "weight" in v and isinstance(v["weight"], (int, float)):
                    entry["weight"] = float(v["weight"])
                if entry:
                    targets[k] = entry

    # Training preference: prefer current production_model
    preferred = _extract_base_model(status) or ""
    return {
        "targets": targets,
        "training": {"preferred_model": preferred} if preferred else {},
    }


def _pick_best_experience(experiences: Any) -> Optional[Dict[str, Any]]:
    """Pick the one with highest similarity_score and complete config from experience list."""
    if not isinstance(experiences, list) or not experiences:
        return None
    candidates: List[Dict[str, Any]] = [e for e in experiences if isinstance(e, dict)]
    if not candidates:
        return None
    candidates.sort(
        key=lambda x: _safe_num(x.get("similarity_score"), 0.0),
        reverse=True,
    )
    best = candidates[0]
    cfg = best.get("config") or {}
    if not isinstance(cfg, dict) or not cfg:
        return None
    return best


def _compute_max_steps(data_size: int, recommended: Dict[str, Any]) -> int:
    """Estimate steps for 1 epoch based on data volume + batch/grad_accum, take reasonable value between 1-2 epochs."""
    if data_size <= 0 or not recommended:
        return _DEFAULT_MAX_STEPS
    batch = max(_safe_int(recommended.get("batch_size"), 1), 1)
    accum = max(_safe_int(recommended.get("grad_accum"), 1), 1)
    eff_batch = batch * accum
    # Steps for 1 epoch
    steps_per_epoch = max(1, data_size // eff_batch)
    # Default 2 epoch cap, minimum 100 steps
    target = steps_per_epoch * 2
    return _clamp(target, 100, _MAX_STEPS_CEILING)


def _adjust_recommended(recommended: Dict[str, Any],
                        experiences: Optional[Dict[str, Any]],
                        data_size: int,
                        quality: Optional[float],
                        diagnosis: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Fine-tune recommended config based on experience + data quality + diagnosis.

    Returns new recommended dict (does not modify original).
    """
    if not isinstance(recommended, dict) or not recommended:
        return recommended
    out = dict(recommended)

    warm_start = False
    similar_run_ids: List[str] = []

    # 1. Experience warm-start: use similar run's (lora_r, lr, batch_size) as seed,
    #    only adopt when similarity >= 0.5 and original recommendation doesn't have more aggressive config
    if experiences:
        cfg = experiences.get("config") or {}
        sim = _safe_num(experiences.get("similarity_score"), 0.0)
        if sim >= 0.5 and isinstance(cfg, dict):
            warm_start = True
            rid = experiences.get("run_id")
            if isinstance(rid, str):
                similar_run_ids.append(rid)

            exp_r = _safe_int(cfg.get("lora_r"), 0)
            exp_lr = _safe_num(cfg.get("lr"), 0.0)
            exp_batch = _safe_int(cfg.get("batch_size"), 0)
            exp_accum = _safe_int(cfg.get("grad_accum"), 0)

            # LoRA r: take experience value, clamp to valid range
            if exp_r > 0:
                out["lora_r"] = _clamp(exp_r, _LORA_R_MIN, _LORA_R_MAX)
                out["alpha"] = out["lora_r"] * 2
            # batch / accum: only adopt when original value is reasonable
            if exp_batch > 0:
                out["batch_size"] = exp_batch
            if exp_accum > 0:
                out["grad_accum"] = exp_accum
            # LR: must fall in valid range
            if exp_lr > 0:
                out["lr"] = _clamp(exp_lr, _LR_FLOOR, _LR_CEILING)

    # 2. LR default: use _LR_DEFAULT when no experience
    if not isinstance(out.get("lr"), (int, float)) or _safe_num(out.get("lr"), 0) <= 0:
        out["lr"] = _LR_DEFAULT
    else:
        out["lr"] = _clamp(_safe_num(out.get("lr"), _LR_DEFAULT),
                           _LR_FLOOR, _LR_CEILING)

    # 3. max_steps: computed from data volume
    out["max_steps"] = _compute_max_steps(data_size, out)

    # 4. Poor data quality -> reduce lora_r (avoid overfitting)
    if quality is not None and quality < 0.4:
        cur_r = _safe_int(out.get("lora_r"), 32)
        if cur_r > 16:
            out["lora_r"] = max(_LORA_R_MIN, cur_r // 2)
            out["alpha"] = out["lora_r"] * 2
            out.setdefault("__warnings__", []).append(
                f"low data quality ({quality:.2f}); halved lora_r to {out['lora_r']}"
            )

    # 5. Diagnosis suggests escalate / critical -> force low-risk config
    if isinstance(diagnosis, dict):
        sev = (diagnosis.get("overall_status") or "").lower()
        if sev == "critical":
            cur_r = _safe_int(out.get("lora_r"), 32)
            out["lora_r"] = min(cur_r, 16)
            out["alpha"] = out["lora_r"] * 2
            out.setdefault("__warnings__", []).append(
                "critical diagnosis — lora_r capped to 16 for safety"
            )
        if diagnosis.get("escalate"):
            out["__should_escalate__"] = True

    # 5.5 Consume loss_monitor.next_run_adjustments
    #   When diagnosis reports overfit/watch signal, apply epochs_cap / weight_decay_boost /
    #   lr_cap to out, so next training round auto-reduces epochs + adds wd + reduces lr.
    if isinstance(diagnosis, dict):
        _nra = diagnosis.get("next_run_adjustments")
        # Only consume when overfit/watch signal is triggered — avoid interfering with normal healthy rounds
        _overfit_signal = (
            diagnosis.get("has_overfit_signal")
            or diagnosis.get("signal_status") in ("overfit_strong", "watch")
            or (isinstance(_nra, dict) and bool(_nra))
        )
        if isinstance(_nra, dict) and _nra and _overfit_signal:
            _applied: List[str] = []
            _rationale = str(_nra.get("rationale") or "loss_monitor next_run_adjustments")

            # epochs_cap: next round cap (default 1, avoid overfitting)
            _ec = _safe_int(_nra.get("epochs_cap"), 0)
            if _ec > 0:
                _cur_ep = _safe_int(out.get("epochs"), 0)
                if _cur_ep > 0:
                    if _cur_ep > _ec:
                        out["epochs"] = _ec
                        _applied.append(f"epochs {_cur_ep}->{_ec}")
                else:
                    # goal has no epochs -> give reasonable cap (avoid mindless 3+)
                    out["epochs"] = min(_ec, 2)
                    _applied.append(f"epochs set to {out['epochs']} (no goal value)")

            # weight_decay_boost: incremental overlay (default 0.01 baseline)
            _wd_boost = _safe_num(_nra.get("weight_decay_boost"), 0.0)
            if _wd_boost > 0:
                _cur_wd = _safe_num(out.get("weight_decay"), 0.01)
                _new_wd = round(_cur_wd + float(_wd_boost), 6)
                out["weight_decay"] = _new_wd
                _applied.append(f"weight_decay {_cur_wd}->{_new_wd} (+{_wd_boost})")

            # lr_cap: force reduce lr cap (None means no limit)
            _lr_cap = _nra.get("lr_cap")
            if _lr_cap is not None:
                _lr_cap_f = _safe_num(_lr_cap, 0.0)
                if _lr_cap_f > 0:
                    _cur_lr = _safe_num(out.get("lr"), _LR_DEFAULT)
                    if _cur_lr > _lr_cap_f:
                        out["lr"] = _lr_cap_f
                        _applied.append(f"lr {_cur_lr}->{_lr_cap_f} (cap)")

            # data_quality_floor: warning only (plan.py doesn't directly change plan based on this,
            # learn.py decides whether to trigger data completion — we just pass intent through to plan field)
            _dq_floor = _safe_num(_nra.get("data_quality_floor"), 0.0)
            if _dq_floor > 0:
                out["data_quality_floor"] = _dq_floor

            # ── Hard floor guard ──
            # After 5.5 section next_run_adjustments applied, clamp key fields to lower bounds,
            # prevent epochs=0 / max_len<512 / lr<1e-5 / max_steps<50 "over-reduction"
            # causing next training to finish in 3 minutes or learn nothing.
            # Trigger condition: _applied non-empty (i.e. actually responding to overfit/watch signal).
            if _applied:
                _hf_applied = []

                # epochs >= 1 (0 epochs = 0 step = no training)
                _cur_ep = _safe_int(out.get("epochs"), 0)
                if _cur_ep < 1:
                    out["epochs"] = _HARD_FLOOR_EPOCHS
                    _hf_applied.append(f"epochs floored {str(_cur_ep)}->{_HARD_FLOOR_EPOCHS}")

                # max_len >= 512 (goal.yaml already requires 1024+, this gives minimum safe lower bound)
                _cur_ml = _safe_int(out.get("max_len"), 0)
                if _cur_ml < 512:
                    out["max_len"] = _HARD_FLOOR_MAX_LEN
                    _hf_applied.append(f"max_len floored {_cur_ml}->{_HARD_FLOOR_MAX_LEN}")

                # lr >= 1e-5 (below this QLoRA barely updates, root cause of 3-minute training runs)
                _cur_lr = _safe_num(out.get("lr"), 0.0)
                if _cur_lr > 0 and _cur_lr < 1e-5:
                    out["lr"] = _HARD_FLOOR_LR
                    _hf_applied.append(f"lr floored {_cur_lr}->{_HARD_FLOOR_LR}")

                # max_steps >= 50 (at least let training run a few steps + eval once, otherwise recall unavailable)
                _cur_ms = _safe_int(out.get("max_steps"), 0)
                if 0 < _cur_ms < 50:
                    out["max_steps"] = _HARD_FLOOR_MAX_STEPS
                    _hf_applied.append(f"max_steps floored {_cur_ms}->{_HARD_FLOOR_MAX_STEPS}")

                if _hf_applied:
                    _applied.extend(_hf_applied)
                    out.setdefault("__warnings__", []).append(
                        "hard floor guard: " + "; ".join(_hf_applied)
                    )

            if _applied:
                out["_next_run_adjustments_applied"] = _applied
                out.setdefault("__warnings__", []).append(
                    f"overfit signal: applied next_run_adjustments ({'; '.join(_applied)}) — {_rationale}"
                )

    # 6. Data volume < MIN -> force small config
    if data_size > 0 and data_size < MIN_DATA_THRESHOLD:
        out["lora_r"] = min(_safe_int(out.get("lora_r"), 32), 16)
        out["alpha"] = out["lora_r"] * 2
        out["batch_size"] = min(_safe_int(out.get("batch_size"), 1), 1)
        out.setdefault("__warnings__", []).append(
            f"data_size {data_size} < {MIN_DATA_THRESHOLD}; small config"
        )

    out["warm_start"] = warm_start
    out["similar_runs"] = similar_run_ids

    # Move __warnings__ to outer level, clean up temp fields
    inner_warnings = out.pop("__warnings__", [])
    if inner_warnings and isinstance(inner_warnings, list):
        out.setdefault("_inner_warnings", []).extend(inner_warnings)

    return out


def _clean_alternatives(alts: Any) -> List[Dict[str, Any]]:
    """Clean alternatives list (ensure each entry is dict and has required fields)."""
    out: List[Dict[str, Any]] = []
    if not isinstance(alts, list):
        return out
    for a in alts:
        if not isinstance(a, dict):
            continue
        if not a.get("base_model"):
            continue
        # Give each alternative a default LR, avoid train stage fallback failure
        if not isinstance(a.get("lr"), (int, float)) or _safe_num(a.get("lr"), 0) <= 0:
            a["lr"] = _LR_DEFAULT
        out.append(a)
    return out


def _slm_model_spec(params: str, arch: str, model_name: str):
    """Build ModelSpec for slm_trainer."""
    from forge.skills.slm_trainer.slm_trainer import ModelSpec
    return ModelSpec(
        params=params,
        arch=arch,
        base_path=model_name,
        tokenizer_path=model_name,
    )


def _build_slm_plan(status: Dict[str, Any],
                    goal: Dict[str, Any],
                    data_size: int,
                    quality: Optional[float],
                    base_model: Optional[str]) -> Dict[str, Any]:
    """Map Forge status into the slm_trainer request contract."""
    import dataclasses

    if _slm_plan_training is None or data_size <= 0:
        return {}

    model_name = str(base_model or "qwen7b")
    sizes = sorted((0.5, 1.5, 3.0, 7.0))
    matched = re.search(r"(\d+(?:\.\d+)?)\s*b\b", model_name, re.IGNORECASE)
    model_size = float(matched.group(1)) if matched else 7.0
    eligible = [size for size in sizes if size <= model_size]
    params = f"{max(eligible or [min(sizes)]):g}B"

    lowered_name = model_name.lower()
    if "llama" in lowered_name:
        arch = "llama3"
    elif "phi" in lowered_name:
        arch = "phi"
    elif "gemma" in lowered_name:
        arch = "gemma"
    else:
        arch = "qwen2"

    training_prefs = goal.get("training") if isinstance(goal.get("training"), dict) else {}
    training_goal = str(
        goal.get("training_goal")
        or training_prefs.get("goal")
        or training_prefs.get("training_goal")
        or "task_specific"
    )
    if quality is None:
        quality_label = "medium"
    elif quality >= 0.7:
        quality_label = "high"
    elif quality >= 0.4:
        quality_label = "medium"
    else:
        quality_label = "low"

    gpu = status.get("gpu") or {}
    vram_budget = (
        _safe_num(gpu.get("vram_avail_gb"), 0)
        or _safe_num(gpu.get("vram_total_gb"), 16.0)
        or 16.0
    )
    plan = _slm_plan_training(
        model_spec=_slm_model_spec(params, arch, model_name),
        training_goal=training_goal,
        data_size=data_size,
        data_quality=quality_label,
        vram_budget_gb=vram_budget,
        output_dir=Path(__file__).resolve().parents[1] / "plans",
    )
    return dataclasses.asdict(plan)


def _apply_slm_plan(recommended: Dict[str, Any], slm_plan: Dict[str, Any]) -> None:
    """Overlay SLM fields onto the legacy recommended-plan schema."""
    model_config = slm_plan.get("model_config") or {}
    training = slm_plan.get("training") or {}
    data = slm_plan.get("data") or {}
    framework = slm_plan.get("framework") or {}
    hardware = slm_plan.get("hardware") or {}
    risks = slm_plan.get("risks") or []
    bits = _safe_int(model_config.get("bits"), 16)

    recommended.update({
        "quantization": f"{bits}-bit " + ("QLoRA" if model_config.get("use_qlora") else "LoRA"),
        "lora_r": _safe_int(model_config.get("lora_r"), 16),
        "alpha": _safe_int(model_config.get("lora_alpha"), 32),
        "lora_dropout": _safe_num(model_config.get("lora_dropout"), 0.05),
        "target_modules": list(model_config.get("target_modules") or []),
        "batch_size": _safe_int(training.get("batch_size"), 2),
        "grad_accum": _safe_int(training.get("grad_accum"), 16),
        "epochs": _safe_int(training.get("epochs"), 1),
        "max_len": _safe_int(data.get("max_seq_length"), 2048),
        "lr": _safe_num(training.get("learning_rate"), 2e-4),
        "warmup_ratio": _safe_num(training.get("warmup_ratio"), 0.03),
        "weight_decay": _safe_num(training.get("weight_decay"), 0.01),
        "estimated_vram_gb": _safe_num(hardware.get("vram_required_gb"), 0),
        "estimated_time_hr": _safe_num(slm_plan.get("estimated_runtime_hours"), 0),
        "risk_level": "high" if len(risks) >= 3 else ("medium" if risks else "low"),
        "framework": framework.get("name"),
        "slm_plan_id": slm_plan.get("plan_id"),
        "_slm_plan": slm_plan,
    })


# ----------------------------------------------------------------------
# Core API
# ----------------------------------------------------------------------

def plan_training(status: Dict[str, Any],
                  goal: Dict[str, Any],
                  diagnosis: Optional[Dict[str, Any]] = None,
                  experience: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
    """Generate training plan (core).

    Args:
      status:    sense phase full snapshot (status["gpu"], status["data"], ...)
      goal:      senses/goal output (target_metric, gap_weighted, trend, ...)
      diagnosis: think/diagnose output (can be empty — agent main flow passes it; unit tests can omit)
      experience: think/experience.search_experience returned similar history (can be empty)

    Returns:
      See module top docstring schema.

    Iron rule: all try/except, any unexpected returns feasible=False + crash warning.
    """
    try:
        return _plan_training_impl(status, goal, diagnosis, experience)
    except Exception as e:  # noqa: BLE001
        # Top-level fallback — never crash the loop
        try:
            reason = f"{type(e).__name__}: {e}"
        except Exception:
            reason = "plan_training crashed (reason unavailable)"
        return {
            "feasible_models": [],
            "recommended": {},
            "alternatives": [],
            "warnings": [f"plan_crashed: {reason}"],
            "feasible": False,
            "block_reason": f"plan_crashed: {reason}",
            "_profile_used": "",
            "_source": "plan_training",
        }


def _plan_training_impl(status: Dict[str, Any],
                        goal: Dict[str, Any],
                        diagnosis: Optional[Dict[str, Any]],
                        experience: Optional[List[Dict[str, Any]]]) -> Dict[str, Any]:
    """Actual implementation of plan_training (wrapped by top-level try/except)."""

    warnings: List[str] = []

    # 0. Input safety: status / goal must at least be dict
    if not isinstance(status, dict):
        status = {}
    if not isinstance(goal, dict):
        goal = {}

    # 1. Key preconditions
    gpu = status.get("gpu") or {}
    gpu_avail = bool(gpu.get("available"))
    if not gpu_avail:
        warnings.append("gpu unavailable — training infeasible")

    data_size = _extract_data_size(status)
    quality = _extract_quality_score(status)
    base_model = goal.get("base_model") or _extract_base_model(status)
    max_seq_len = _extract_max_seq_len(status)

    if data_size <= 0:
        warnings.append("data_size <= 0 — no training data, plan is placeholder")

    # 2. Build goal dict (adapt to gpu_advisor signature)
    advisor_goal = _build_goal_dict(status, goal)

    # 3. Call gpu_advisor (it has its own top-level try/except, won't crash)
    if _recommend is None:
        # gpu_advisor unavailable — degrade mode: use pure rules to generate minimal recommendation
        rec: Dict[str, Any] = {
            "feasible_models": [],
            "recommended": {
                "base_model": base_model or "Qwen3-8B-Instruct",
                "quantization": "4-bit (NF4)",
                "lora_r": 16,
                "alpha": 32,
                "batch_size": 1,
                "grad_accum": 4,
                "max_len": max_seq_len or 1024,
                "lr": _LR_DEFAULT,
                "estimated_vram_gb": "unknown",
                "estimated_time_hr": "unknown",
                "risk_level": "unknown",
                "notes": "degraded — gpu_advisor module unavailable",
            },
            "alternatives": [],
            "warnings": ["gpu_advisor module not importable"],
            "_profile_used": "",
        }
        warnings.append("gpu_advisor module unavailable — degraded plan")
    else:
        try:
            rec = _recommend(gpu, advisor_goal, data_size)
        except Exception as e:  # noqa: BLE001
            # _recommend already has try/except, this layer is just double insurance
            warnings.append(f"gpu_advisor exception: {type(e).__name__}: {e}")
            rec = {
                "feasible_models": [],
                "recommended": {},
                "alternatives": [],
                "warnings": [f"advisor_crashed: {e}"],
                "_profile_used": "",
            }

    # 4. Extract advisor output
    feasible_models: List[str] = list(rec.get("feasible_models") or [])
    recommended: Dict[str, Any] = dict(rec.get("recommended") or {})
    # Force override: goal's base_model takes priority over advisor recommendation
    recommended["base_model"] = base_model or recommended.get("base_model")
    # base_model already overridden to goal target, but advisor's estimated_vram_gb
    # still based on production_model -> precondition misjudges "will OOM".
    # Sync correct estimate by base_model size family.
    _bm_for_vram = str(base_model or recommended.get("base_model") or "")
    _m = re.search(r"[-_](\d+(?:\.\d+)?)\s*([BMK])\b", _bm_for_vram, re.IGNORECASE)
    if _m:
        _fam = f"{_m.group(1).rstrip('.0')}{_m.group(2).upper()}"
        _vram_by_family = {
            "0.5B": "2-3", "1.5B": "4-6", "3B": "6-9", "7B": "9-12",
            "8B": "11-14", "14B": "20-26", "32B": "40-64",
        }
        if _fam in _vram_by_family:
            _vram_est = _vram_by_family[_fam]
            # seq_len adjustment: yaml measured based on seq=1024, seq doubling activates VRAM approx linear growth
            _seq_cur = int(recommended.get("max_len", 1024) or 1024)
            if _seq_cur and _seq_cur != 1024:
                _em = re.search(r"(\d+(?:\.\d+)?)\s*-\s*(\d+(?:\.\d+)?)", _vram_est)
                if _em:
                    _lo, _hi = float(_em.group(1)), float(_em.group(2))
                    _factor = 0.4 + 0.6 * (_seq_cur / 1024.0)
                    _vram_est = f"{_lo * _factor:.0f}-{_hi * _factor:.0f}"
            recommended["estimated_vram_gb"] = _vram_est

    # Apply slm_trainer main plan first; goal explicit config and historical experience still apply after.
    try:
        slm_plan = _build_slm_plan(status, goal, data_size, quality, base_model)
    except Exception as e:  # noqa: BLE001
        slm_plan = {}
        warnings.append(f"slm_trainer exception: {type(e).__name__}: {e}")
    if slm_plan:
        _apply_slm_plan(recommended, slm_plan)
        warnings.append(
            f"slm_trainer plan applied ({slm_plan.get('plan_id')}) and persisted under plans/"
        )
    else:
        warnings.append("slm_trainer plan unavailable — gpu_advisor fallback values retained")

    # Force override: goal's training.method takes priority over advisor default
    recommended["training_method"] = (
        (goal.get("training") or {}).get("method")
        or recommended.get("training_method")
        or "lora"
    )
    _gt = goal.get("training") or {}
    if _gt.get("lora_r") is not None:
        recommended["lora_r"] = int(_gt["lora_r"])
        recommended["alpha"] = int(_gt.get("lora_alpha", recommended["lora_r"] * 2))
    if _gt.get("lr") is not None:
        recommended["lr"] = float(_gt["lr"])
    if _gt.get("epochs") is not None:
        recommended["epochs"] = int(_gt["epochs"])
    # goal.seq_len is only a preference cap, doesn't force override gpu_advisor recommendation.
    # gpu_advisor already gives max_len based on local GPU capacity and auto-reduces seq when over capacity,
    # forcing override here would bypass VRAM adaptation, causing 16GB card to OOM at seq=2048.
    if _gt.get("seq_len") is not None and _gt.get("seq_len") < recommended.get("max_len", 9999):
        recommended["max_len"] = int(_gt["seq_len"])
    alternatives: List[Dict[str, Any]] = list(rec.get("alternatives") or [])
    profile_used = str(rec.get("_profile_used") or "")
    advisor_warnings: List[str] = list(rec.get("warnings") or [])

    # 5. Experience warm-start: pick best similar run
    best_exp = _pick_best_experience(experience)
    if best_exp:
        warnings.append(
            f"warm-start from experience run_id={best_exp.get('run_id')} "
            f"sim={_safe_num(best_exp.get('similarity_score'), 0):.2f}"
        )
    else:
        # No historical experience is not an error, but record for diagnosis
        if experience is not None:
            warnings.append("no usable experience match (empty/incomplete)")

    # 6. Adjust recommended config (warm-start + quality + data_size + diagnosis)
    if recommended:
        recommended = _adjust_recommended(
            recommended, best_exp, data_size, quality,
            diagnosis if isinstance(diagnosis, dict) else None,
        )
        # Lift _inner_warnings to top level
        inner = recommended.pop("_inner_warnings", [])
        if isinstance(inner, list):
            warnings.extend(inner)

    # 7. Clean alternatives
    alternatives = _clean_alternatives(alternatives)

    # 8. Merge advisor warnings
    warnings.extend(advisor_warnings)

    # 9. Block judgment
    feasible = True
    block_reason: Optional[str] = None

    if not gpu_avail:
        feasible = False
        block_reason = "gpu_unavailable"
    elif data_size < MIN_DATA_THRESHOLD:
        feasible = False
        block_reason = (
            f"insufficient_data ({data_size} < {MIN_DATA_THRESHOLD})"
        )
    elif not recommended or not recommended.get("base_model"):
        feasible = False
        block_reason = "advisor_returned_no_recommendation"

    # Diagnosis escalate takes priority (but still produces plan, giving caller complete info)
    if isinstance(diagnosis, dict) and diagnosis.get("escalate"):
        if recommended.get("__should_escalate__"):
            recommended.pop("__should_escalate__", None)
        warnings.append(
            "diagnosis.escalate=true — caller should consider escalating "
            "instead of executing plan"
        )

    # 10. Assemble final output
    final_warnings: List[str] = []
    for w in warnings:
        if isinstance(w, str) and w and w not in final_warnings:
            final_warnings.append(w)

    return {
        "feasible_models": feasible_models,
        "recommended": recommended,
        "alternatives": alternatives,
        "warnings": final_warnings,
        "feasible": feasible,
        "block_reason": block_reason,
        "_profile_used": profile_used,
        "_source": "plan_training",
    }


# ----------------------------------------------------------------------
# CLI smoke
# ----------------------------------------------------------------------


def plan_collection(status: Dict[str, Any],
                   goal: Dict[str, Any],
                   diagnosis: Dict[str, Any],
                   experience: Any) -> Dict[str, Any]:
    """Generate data collection plan.

    Args:
        status: sense full snapshot
        goal: senses/goal.run_all() output
        diagnosis: think/diagnose output (contains suggested_action='collect')
        experience: search_experience returned

    Returns:
        {
            "feasible": bool,
            "goal_yaml_path": str | None,
            "sources_to_use": [str],
            "estimated_duration_min": float,
            "block_reason": None | str,
            "warnings": [str],
            "_source": "plan_collection",
        }
    """
    try:
        # Default false
        result: Dict[str, Any] = {
            "feasible": False,
            "goal_yaml_path": None,
            "sources_to_use": [],
            "estimated_duration_min": 0.0,
            "block_reason": None,
            "warnings": [],
            "_source": "plan_collection",
        }

        # 1. Find Goal YAML: prefer status.goal.goal_yaml_path, fallback status.goal.path
        g = goal if isinstance(goal, dict) else {}
        yaml_path = (
            g.get("goal_yaml_path")
            or g.get("yaml_path")
            or g.get("path")
        )
        if not yaml_path:
            result["block_reason"] = "no goal_yaml_path in goal"
            return result

        yaml_path = os.path.expanduser(yaml_path)
        if not os.path.isfile(yaml_path):
            result["block_reason"] = f"goal yaml not found: {yaml_path}"
            return result

        # 2. Read Goal YAML's dataset.sources
        try:
            import yaml as _yaml  # type: ignore
        except ImportError:
            result["block_reason"] = "PyYAML not installed"
            return result

        try:
            with open(yaml_path, "r", encoding="utf-8") as f:
                data = _yaml.safe_load(f) or {}
        except Exception as e:
            result["block_reason"] = f"yaml parse failed: {e}"
            return result

        sources = (data.get("dataset", {}) or {}).get("sources") or []
        if not sources:
            result["block_reason"] = "no dataset.sources in goal yaml"
            return result

        result["feasible"] = True
        result["goal_yaml_path"] = yaml_path
        result["sources_to_use"] = [s.get("name") or s.get("type", "?") for s in sources]
        # Estimate: local_file 1 min / 1000 docs; others calibrate after Phase 2+ measurement
        # Simple: sources count * 5 min
        result["estimated_duration_min"] = float(len(sources) * 5)

        return result
    except Exception as e:
        # Must not let plan crash entirely
        return {
            "feasible": False,
            "goal_yaml_path": None,
            "sources_to_use": [],
            "estimated_duration_min": 0.0,
            "block_reason": f"plan_collection exception: {type(e).__name__}: {e}",
            "warnings": [str(e)],
            "_source": "plan_collection",
        }


if __name__ == "__main__":  # pragma: no cover
    import json

    # GPU name dynamically read from gpu_profiles.yaml (machine-difference configuration)
    try:
        from forge.think.gpu_advisor import load_profiles as _load_profiles_for_smoke
        _gp = _load_profiles_for_smoke()
        _default_gpu_name = next(
            (prof.get("name", "unknown") for prof in _gp.get("profiles", {}).values()
             if prof.get("name")),
            "unknown",
        )
    except Exception:
        _default_gpu_name = "unknown"

    fake_status = {
        "gpu": {
            "available": True,
            "count": 1,
            "primary": {"name": _default_gpu_name},
            "vram_total_gb": 15.9,
            "vram_used_gb": 4.0,
            "vram_avail_gb": 11.5,
            "temp_c": 43,
            "util_pct": 5,
            "power_w": 35,
        },
        "data": {
            "available": True,
            "new_count": 12000,
            "quality_distribution": {"high": 8000, "medium": 3000, "low": 1000},
        },
        "model": {
            "available": True,
            "production_model": "yingxin:qwen3-8b-v10",
            "lora_adapter_path": "/home/bwang/.forge/checkpoints/latest",
        },
    }
    fake_goal = {
        "available": True,
        "goal_id": "sfbt_v10",
        "targets": {
            "sfbt_compliance": {"current": 0.42, "target": 0.5, "gap_pct": 0.16, "weight": 0.7},
            "anti_sfbt_rate": {"current": 0.05, "target": 0.02, "gap_pct": 0.0, "weight": 0.3},
        },
        "gap_weighted": 0.16,
        "trend": "converging",
    }
    fake_diag = {"overall_status": "ok", "escalate": False, "suggested_action": "train"}
    fake_exp = [
        {
            "run_id": "v10_20260629_1800",
            "config": {"lora_r": 32, "batch_size": 2, "grad_accum": 4, "lr": 2e-4},
            "achieved_metric": 0.42,
            "similarity_score": 0.87,
        }
    ]

    out = plan_training(fake_status, fake_goal, fake_diag, fake_exp)
    print(json.dumps(out, indent=2, ensure_ascii=False))

    # Assert key fields
    assert out["feasible"], f"happy path must be feasible: {out}"
    assert out["recommended"]["base_model"], "base_model missing"
    assert "warm_start" in out["recommended"], "warm_start flag missing"
    assert out["_source"] == "plan_training"

    # Error path 1: GPU unavailable
    bad_status = dict(fake_status)
    bad_status["gpu"] = {"available": False, "vram_avail_gb": 0.0}
    out_bad = plan_training(bad_status, fake_goal, fake_diag, fake_exp)
    assert not out_bad["feasible"], f"gpu unavailable must block: {out_bad}"
    assert out_bad["block_reason"] == "gpu_unavailable", out_bad

    # Error path 2: insufficient data
    small = dict(fake_status)
    small["data"] = {"available": True, "new_count": 10}
    out_small = plan_training(small, fake_goal, fake_diag, fake_exp)
    assert not out_small["feasible"], f"small data must block: {out_small}"
    assert "insufficient_data" in (out_small["block_reason"] or ""), out_small

    # Error path 3: empty status (fallback must not crash)
    out_empty = plan_training({}, {}, None, None)
    assert "warnings" in out_empty and out_empty["warnings"], out_empty

    # Error path 4: when advisor crashes, slm_trainer main plan should continue taking over
    import sys as _sys
    _plan_mod = _sys.modules[__name__]
    orig_rec = _plan_mod._recommend
    def _boom_rec(*a, **kw):
        raise RuntimeError("simulated advisor crash")
    _plan_mod._recommend = _boom_rec
    try:
        out_crash = plan_training(fake_status, fake_goal, fake_diag, fake_exp)
    finally:
        _plan_mod._recommend = orig_rec
    assert out_crash["feasible"], f"slm fallback must keep advisor crash feasible: {out_crash}"
    assert out_crash["recommended"].get("slm_plan_id"), out_crash
    assert any("advisor_crashed" in w or "advisor exception" in w
               for w in out_crash["warnings"]), out_crash

    # Top-level plan_training crash test: monkeypatch _plan_training_impl
    orig_impl = _plan_mod._plan_training_impl
    def _boom_impl(*a, **kw):
        raise RuntimeError("simulated impl crash")
    _plan_mod._plan_training_impl = _boom_impl
    try:
        out_crash2 = plan_training(fake_status, fake_goal, fake_diag, fake_exp)
    finally:
        _plan_mod._plan_training_impl = orig_impl
    assert not out_crash2["feasible"], f"top-level crash must be blocked: {out_crash2}"
    assert any("plan_crashed" in w for w in out_crash2["warnings"]), out_crash2

    print("[plan] smoke + 5 error-path assertions: OK")

# ── plan_collection smoke test ──
def _test_plan_collection():
    """Smoke test: plan_collection on a temp goal yaml with data unavailable."""
    import os
    # Write a temp goal yaml
    tmp_yaml = "/tmp/_plan_collection_test.yaml"
    with open(tmp_yaml, "w") as f:
        f.write("""
goal_id: test_collect_v1
dataset:
  sources:
    - type: local_file
      name: smoke_src
      path: /tmp
      formats: [txt]
""")
    fake_status = {"data": {"available": False, "new_count": 0}}
    fake_goal = {"goal_yaml_path": tmp_yaml, "goal_id": "test_collect_v1"}
    fake_diag = {"suggested_action": "collect"}
    fake_exp = []

    out = plan_collection(fake_status, fake_goal, fake_diag, fake_exp)
    assert out["feasible"], out
    assert out["goal_yaml_path"] == tmp_yaml, out
    assert out["sources_to_use"] == ["smoke_src"], out
    assert out["estimated_duration_min"] > 0, out
    print("[plan_collection] basic OK")

    # Missing yaml path
    out2 = plan_collection(fake_status, {}, fake_diag, [])
    assert not out2["feasible"]
    assert "no goal_yaml_path" in out2["block_reason"]
    print("[plan_collection] missing yaml OK")

    # Missing yaml file
    out3 = plan_collection(fake_status, {"goal_yaml_path": "/nonexistent.yaml"}, fake_diag, [])
    assert not out3["feasible"]
    assert "not found" in out3["block_reason"]
    print("[plan_collection] missing file OK")

    try:
        os.unlink(tmp_yaml)
    except FileNotFoundError:
        pass  # already deleted during test

_test_plan_collection()