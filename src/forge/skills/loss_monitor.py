"""skills/loss_monitor.py — in-training loss real-time monitor + overfit intervention decision

Design points:
  1. **Pure-function first**: this module only depends on stdlib (json/re/os/math), no torch/transformers dependency,
     can be called directly in parent process / child process / unit tests, no environment side effects.
  2. **Three-layer signal**: train_loss / eval_loss / derived gap (eval - train).
     - train_loss alone being low (<0.3) cannot confirm overfit (Focal Loss / small dataset naturally low)
     - must have eval_loss rising or gap widening to trigger strong intervention (early_stop)
     - when only train_loss observable during training, trigger weak intervention (lr_drop) instead of direct stop
  3. **Persistence contract**: <out_dir>/live_loss.json (atomic rename), parent process poll to get it.
     JSON keys: {ts, step, train_loss, eval_loss, gap, status, intervention,
                 consecutive_low_steps, history_summary}.
  4. **Backward compatible**: old metrics.json final_loss < 0.3 overfit judgment preserved, this module
     only adds "in-flight" capability, doesn't touch existing logic.

Trigger thresholds (can be overridden):
  OVERFIT_TRAIN_LOSS_THRESHOLD  = 0.3   # train_loss below this counts as "too low"
  OVERFIT_GAP_THRESHOLD         = 0.15  # eval_loss - train_loss > 0.15 counts as "gap widening"
  OVERFIT_PATIENCE_STEPS        = 50    # consecutive N logging events staying "too low" to trigger
  EVAL_INFLIGHT_RATIO           = 0.5   # eval step count / total step count >= 0.5 adopts eval signal
  LR_DROP_FACTOR                = 0.5   # lr discount on weak intervention
"""
from __future__ import annotations

import json
import os
import time
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

# ── Default thresholds (centralized tuning, 1 change affects 5 places) ───────────────────────────
OVERFIT_TRAIN_LOSS_THRESHOLD: float = 0.3      # train_loss < this counts as too low
OVERFIT_GAP_THRESHOLD: float = 0.15            # eval_loss - train_loss > this counts as overfit
OVERFIT_PATIENCE_STEPS: int = 50               # consecutive N steps staying too low -> trigger
LR_DROP_FACTOR: float = 0.5                    # weak intervention lr discount
EVAL_INFLIGHT_RATIO: float = 0.5               # eval progress (eval_step / total_step) threshold
LOG_FILE_NAME: str = "live_loss.json"           # sidecar file parent process polls

# Status enum (strings not enum, JSON friendly)
STATUS_HEALTHY = "healthy"                     # training normal, no signal
STATUS_WATCH = "watch"                         # training loss persistently low, weak observation
STATUS_OVERFIT_STRONG = "overfit_strong"       # eval signal also confirms overfit -> strong intervention early_stop
STATUS_INSUFFICIENT = "insufficient_data"      # too few steps, no conclusion


# ── 1. Parse: HF Trainer log_history -> training sequence ──────────────────────────
def parse_trainer_log_history(
    log_history: Iterable[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Split HF Trainer.state.log_history into train / eval sequences.

    Args:
        log_history: Iterable[dict], each entry like {"loss": 0.5, "epoch": 0.1, "step": 5}
            or {"eval_loss": 0.4, "epoch": 1.0, "step": 100}

    Returns:
        (train_seq, eval_seq) — two lists, each entry contains {step, epoch, loss}
        Failed / missing-field entries silently skipped, no raise.
    """
    train_seq: List[Dict[str, Any]] = []
    eval_seq: List[Dict[str, Any]] = []
    try:
        for entry in log_history or []:
            if not isinstance(entry, dict):
                continue
            step = entry.get("step")
            epoch = entry.get("epoch")
            if "loss" in entry and entry["loss"] is not None:
                try:
                    train_seq.append({
                        "step": int(step) if step is not None else None,
                        "epoch": float(epoch) if epoch is not None else None,
                        "loss": float(entry["loss"]),
                    })
                except (TypeError, ValueError):
                    continue
            if "eval_loss" in entry and entry["eval_loss"] is not None:
                try:
                    eval_seq.append({
                        "step": int(step) if step is not None else None,
                        "epoch": float(epoch) if epoch is not None else None,
                        "loss": float(entry["eval_loss"]),
                    })
                except (TypeError, ValueError):
                    continue
    except Exception:
        pass
    return train_seq, eval_seq


# ── 2. Detect: given current sequence, judge overfit signal strength ────────────────────────────
def detect_overfit_signal(
    train_seq: Sequence[Dict[str, Any]],
    eval_seq: Sequence[Dict[str, Any]],
    *,
    train_threshold: float = OVERFIT_TRAIN_LOSS_THRESHOLD,
    gap_threshold: float = OVERFIT_GAP_THRESHOLD,
    patience_steps: int = OVERFIT_PATIENCE_STEPS,
    min_total_train_steps: int = 20,
) -> Dict[str, Any]:
    """Judge overfit signal from train/eval sequences.

    Returns:
        {
          "status": STATUS_HEALTHY | STATUS_WATCH | STATUS_OVERFIT_STRONG |
                    STATUS_INSUFFICIENT,
          "consecutive_low_steps": int,    # how many recent steps train_loss persistently below threshold
          "current_train_loss": float|None,
          "current_eval_loss": float|None,
          "eval_train_gap": float|None,   # eval_loss - latest_train_loss
          "should_early_stop": bool,      # strong intervention (real stop)
          "should_watch": bool,           # weak intervention (re-observe / adjust lr)
          "reason": str,
        }
    """
    if len(train_seq) < min_total_train_steps:
        return {
            "status": STATUS_INSUFFICIENT,
            "consecutive_low_steps": 0,
            "current_train_loss": train_seq[-1]["loss"] if train_seq else None,
            "current_eval_loss": eval_seq[-1]["loss"] if eval_seq else None,
            "eval_train_gap": None,
            "should_early_stop": False,
            "should_watch": False,
            "reason": (
                f"insufficient train steps ({len(train_seq)} < "
                f"{min_total_train_steps})"
            ),
        }

    # A. Consecutive low steps (count from tail forward, until loss >= threshold or start)
    consecutive_low = 0
    for entry in reversed(train_seq):
        try:
            if entry["loss"] < train_threshold:
                consecutive_low += 1
            else:
                break
        except (KeyError, TypeError):
            break
    cur_train = train_seq[-1].get("loss") if train_seq else None
    cur_eval = eval_seq[-1].get("loss") if eval_seq else None
    gap: Optional[float] = None
    if cur_eval is not None and cur_train is not None:
        try:
            gap = float(cur_eval) - float(cur_train)
        except (TypeError, ValueError):
            gap = None

    # B. Weak signal: training loss persistently low (no eval signal)
    if consecutive_low >= patience_steps and (not eval_seq or cur_eval is None):
        return {
            "status": STATUS_WATCH,
            "consecutive_low_steps": consecutive_low,
            "current_train_loss": cur_train,
            "current_eval_loss": cur_eval,
            "eval_train_gap": gap,
            "should_early_stop": False,
            "should_watch": True,
            "reason": (
                f"train_loss<{train_threshold} persistently {consecutive_low} steps "
                f"(>= patience {patience_steps}), no eval data -> weak watch"
            ),
        }

    # C. Strong signal: eval observed + gap widening -> real overfit
    if (
        consecutive_low >= patience_steps
        and cur_eval is not None
        and gap is not None
        and gap > gap_threshold
    ):
        return {
            "status": STATUS_OVERFIT_STRONG,
            "consecutive_low_steps": consecutive_low,
            "current_train_loss": cur_train,
            "current_eval_loss": cur_eval,
            "eval_train_gap": gap,
            "should_early_stop": True,
            "should_watch": False,
            "reason": (
                f"train_loss<{train_threshold} persistently {consecutive_low} steps "
                f"+ eval_loss {cur_eval:.4f} - train_loss {cur_train:.4f} "
                f"= gap {gap:.4f} > {gap_threshold} -> overfit confirmed"
            ),
        }

    # D. Medium: training loss low + eval_loss also low -> may be "learning well", only watch
    if consecutive_low >= patience_steps and cur_eval is not None and gap is not None:
        return {
            "status": STATUS_WATCH,
            "consecutive_low_steps": consecutive_low,
            "current_train_loss": cur_train,
            "current_eval_loss": cur_eval,
            "eval_train_gap": gap,
            "should_early_stop": False,
            "should_watch": True,
            "reason": (
                f"train_loss<{train_threshold} persistently {consecutive_low} steps, "
                f"eval_loss {cur_eval:.4f} vs train_loss {cur_train:.4f} "
                f"gap {gap:.4f} not large -> watch only"
            ),
        }

    # E. Healthy
    return {
        "status": STATUS_HEALTHY,
        "consecutive_low_steps": consecutive_low,
        "current_train_loss": cur_train,
        "current_eval_loss": cur_eval,
        "eval_train_gap": gap,
        "should_early_stop": False,
        "should_watch": False,
        "reason": "train_loss normal fluctuation, no overfit signal",
    }


# ── 3. Recommend: given detection result, produce specific intervention action + lesson suggestions ──────────────────
def recommend_intervention(
    signal: Dict[str, Any],
    current_lr: Optional[float] = None,
    *,
    lr_drop_factor: float = LR_DROP_FACTOR,
) -> Dict[str, Any]:
    """Produce intervention recommendation from overfit signal (for next round / current training).

    Returns:
        {
          "action": "none" | "watch" | "lr_drop" | "early_stop",
          "reason": str,
          "suggested_lr": float|None,         # lr current training can immediately drop to
          "next_run_adjustments": {           # for next round (learn -> diagnose)
              "epochs_cap": int,              # suggested cap (default 1)
              "weight_decay_boost": float,    # increment (default 0.05)
              "data_quality_floor": float,    # data quality score floor (default 0.7)
              "lr_cap": float|None,           # suggested lr cap
              "rationale": str,
          },
        }
    """
    status = signal.get("status", STATUS_HEALTHY)
    if status == STATUS_HEALTHY or status == STATUS_INSUFFICIENT:
        return {
            "action": "none",
            "reason": signal.get("reason", "no intervention"),
            "suggested_lr": None,
            "next_run_adjustments": {},
        }
    if status == STATUS_WATCH:
        # Weak signal: suggest lr drop, don't stop training
        suggested_lr = None
        if current_lr and current_lr > 0:
            suggested_lr = round(float(current_lr) * float(lr_drop_factor), 8)
        return {
            "action": "lr_drop",
            "reason": signal.get("reason", "watch"),
            "suggested_lr": suggested_lr,
            "next_run_adjustments": {
                "epochs_cap": 1,
                "weight_decay_boost": 0.05,
                "data_quality_floor": 0.7,
                "lr_cap": (
                    float(current_lr) * float(lr_drop_factor)
                    if current_lr else None
                ),
                "rationale": (
                    "train_loss persistently below threshold but no eval confirmation, "
                    "next round reduce epochs + add weight_decay to prevent overfit"
                ),
            },
        }
    # STATUS_OVERFIT_STRONG
    return {
        "action": "early_stop",
        "reason": signal.get("reason", "overfit confirmed"),
        "suggested_lr": None,
        "next_run_adjustments": {
            "epochs_cap": 1,
            "weight_decay_boost": 0.1,
            "data_quality_floor": 0.8,
            "lr_cap": (
                float(current_lr) * float(lr_drop_factor)
                if current_lr else None
            ),
            "rationale": (
                "eval-train gap widening confirms overfit, "
                "next round must reduce epochs + add weight_decay + use higher quality data"
            ),
        },
    }


# ── 4. Persistence: live_loss.json atomic write (for parent process polling) ─────────────
def write_live_loss(
    out_dir: str,
    payload: Dict[str, Any],
    *,
    filename: str = LOG_FILE_NAME,
) -> Optional[str]:
    """atomic write live_loss.json to <out_dir>/<filename>.

    Returns: file absolute path; None on failure (silent skip, don't block training).
    """
    if not out_dir:
        return None
    try:
        os.makedirs(out_dir, exist_ok=True)
        target = os.path.join(out_dir, filename)
        tmp = target + f".tmp.{os.getpid()}"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, default=str)
        os.replace(tmp, target)
        return target
    except Exception:
        return None


def read_live_loss(
    out_dir: str,
    *,
    filename: str = LOG_FILE_NAME,
) -> Optional[Dict[str, Any]]:
    """Parent process polling reads live_loss.json, returns None if file missing/corrupted."""
    if not out_dir:
        return None
    try:
        target = os.path.join(out_dir, filename)
        if not os.path.isfile(target):
            return None
        with open(target, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else None
    except Exception:
        return None


# ── 5. Convenience facade: parse + detect + write three-in-one (for callback single call) ────
def update_live_loss_from_history(
    out_dir: str,
    log_history: Iterable[Dict[str, Any]],
    *,
    run_id: str = "",
    train_threshold: float = OVERFIT_TRAIN_LOSS_THRESHOLD,
    gap_threshold: float = OVERFIT_GAP_THRESHOLD,
    patience_steps: int = OVERFIT_PATIENCE_STEPS,
    current_lr: Optional[float] = None,
) -> Dict[str, Any]:
    """Parse log_history -> detect signal -> recommend intervention -> persist live_loss.json.

    For TrainerCallback.on_log to call directly (single call, pure function + atomic write).

    Returns: dict of live_loss.json written content (contains signal + intervention).
    """
    train_seq, eval_seq = parse_trainer_log_history(log_history)
    signal = detect_overfit_signal(
        train_seq, eval_seq,
        train_threshold=train_threshold,
        gap_threshold=gap_threshold,
        patience_steps=patience_steps,
    )
    intervention = recommend_intervention(signal, current_lr=current_lr)
    payload: Dict[str, Any] = {
        "ts": time.time(),
        "run_id": run_id,
        "step": (
            train_seq[-1].get("step") if train_seq else
            eval_seq[-1].get("step") if eval_seq else None
        ),
        "epoch": (
            train_seq[-1].get("epoch") if train_seq else
            eval_seq[-1].get("epoch") if eval_seq else None
        ),
        "train_loss": signal.get("current_train_loss"),
        "eval_loss": signal.get("current_eval_loss"),
        "gap": signal.get("eval_train_gap"),
        "signal_status": signal.get("status"),
        "consecutive_low_steps": signal.get("consecutive_low_steps"),
        "intervention_action": intervention.get("action"),
        "intervention_reason": intervention.get("reason"),
        "intervention_suggested_lr": intervention.get("suggested_lr"),
        "next_run_adjustments": intervention.get("next_run_adjustments", {}),
        "n_train_logged": len(train_seq),
        "n_eval_logged": len(eval_seq),
    }
    write_live_loss(out_dir, payload)
    return payload


# ── 6. Parent process independent judgment: fallback (when child process callback write crash/stuck parent process judges itself) ──────
def parent_overfit_check(
    live_payload: Optional[Dict[str, Any]],
    *,
    min_consecutive_low: int = OVERFIT_PATIENCE_STEPS,
) -> Tuple[bool, str]:
    """Parent process polling independently reads live_loss.json to judge whether to kill child process.

    Design: child process _LiveLossCallback is main path; here is defense-in-depth —
    when callback didn't trigger should_training_stop (e.g. on_log stuck / Trainer
    didn't complete one log), parent process falls back based on live_loss.json, avoiding "silly run through 3 epochs".

    Returns: (should_kill, reason_str).
    """
    if not live_payload or not isinstance(live_payload, dict):
        return False, "no_live_payload"
    action = live_payload.get("intervention_action")
    status = live_payload.get("signal_status")
    consec = int(live_payload.get("consecutive_low_steps") or 0)
    # Strong signal: callback already judged early_stop, parent process fallback believes and kills
    if action == "early_stop" or status == STATUS_OVERFIT_STRONG:
        return True, (
            f"parent_overfit_guard: {status}/{action}, "
            f"consecutive_low={consec} >= {min_consecutive_low}, "
            f"reason={live_payload.get('intervention_reason', '?')}"
        )
    # Weak signal: training loss persistently low, but callback didn't trigger stop -> parent process only watches, doesn't kill
    if action == "lr_drop" or status == STATUS_WATCH:
        return False, (
            f"parent_watch_only: {status}/{action}, "
            f"consecutive_low={consec} (no eval confirmation, don't force kill)"
        )
    return False, "no_signal"