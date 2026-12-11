"""
think/decide.py — post-training decision tree

Implements four post-training decisions:
      Target met -> notify -> wait
      Improved but not met -> adjust and retrain
      Regressed -> rollback
      4 consecutive no-progress -> escalate to human

C3 fix: 4 invalid adjustments -> force ESCALATE

Input contract:
  eval_result: latest evaluation result
    {
      'level': 'L1'|'L2'|'L3',
      'passed': bool,
      'score': float|None,
      'metrics': {...},
      'details': [...]
    }
    None / {} means no evaluation result for this round.

  training_history: historical eval_result list (chronological order)
    Used for trend calculation and historical best_score.

  persistent: PersistentState.data dict
    {
      'goal_threshold': float,              # target score (pass threshold)
      'target_metric': str,                 # target metric name
      'consecutive_no_progress': int,       # consecutive no-progress count (>=4 -> escalate)
      'consecutive_invalid_adjusts': int,   # consecutive invalid adjustment count (>=4 -> escalate, C3)
      'current_checkpoint_id': str|None,    # current checkpoint
      'previous_checkpoint_id': str|None,   # last successful checkpoint (for rollback)
      'previous_score': float|None,         # previous round score
      'best_score': float|None,             # historical best score
      'gpu_oom': bool,                      # whether GPU OOM occurred this round
      'training_attempts': int,             # attempts in this session
    }

Output contract:
  {
    'decision': str,        # 'done'|'rollback'|'continue'|'escalate'|'no_eval'|'oom'|'error'
    'next_action': str,     # in {wait, train, escalate, retrain, rollback}
    'reason': str,          # human-readable explanation
    'detail': {...},        # decision basis (score, delta, attempt counts...)
    'should_update_state': {  # fields caller should write back to persistent
      'consecutive_no_progress': int,
      'consecutive_invalid_adjusts': int,
      'previous_score': float|None,
      'previous_checkpoint_id': str|None,
      'best_score': float|None,
    }
  }
"""

from typing import Any, Dict, List, Optional


# Decision threshold constants
NO_PROGRESS_ESCALATE = 4      # 4 consecutive no-progress -> escalate
INVALID_ADJUST_ESCALATE = 4   # C3 fix: 4 consecutive invalid adjustments -> escalate
MIN_IMPROVEMENT = 1e-6        # minimum delta to judge "improvement" (prevent float jitter)


def _safe_float(x: Any) -> Optional[float]:
    """Convert x to float, return None on failure."""
    try:
        if x is None:
            return None
        return float(x)
    except (TypeError, ValueError):
        return None


def _make_state_update(persistent: Dict[str, Any], eval_result: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Generate fields to write back to persistent (does not modify original dict, caller merges)."""
    score = _safe_float((eval_result or {}).get("score")) if eval_result else None
    prev_best = _safe_float(persistent.get("best_score"))
    cur_ckpt = persistent.get("current_checkpoint_id")
    new_best = prev_best
    if score is not None:
        if prev_best is None or score > prev_best:
            new_best = score
    return {
        "previous_score": score,
        "previous_checkpoint_id": cur_ckpt,
        "best_score": new_best,
    }


def decide_next(
    eval_result: Optional[Dict[str, Any]],
    training_history: List[Dict[str, Any]],
    persistent: Dict[str, Any],
) -> Dict[str, Any]:
    """Decision: what to do after an evaluation completes.

    Args:
        eval_result: this round's evaluation result (None means no evaluation).
        training_history: historical evaluation results (chronological).
        persistent: persistent state dict.

    Returns:
        Decision dict (see module top contract).
    """
    try:
        # ── GPU OOM takes highest priority ──
        # OOM is a real hardware fault signal, no need for history fallback — escalate directly
        if persistent.get("gpu_oom"):
            return {
                "decision": "oom",
                "next_action": "escalate",
                "reason": "GPU OOM detected during training — escalate to human",
                "detail": {"gpu_oom": True},
                "should_update_state": _make_state_update(persistent, eval_result),
            }

        # ── No evaluation result -> wait ──
        if not eval_result or not isinstance(eval_result, dict):
            return {
                "decision": "no_eval",
                "next_action": "wait",
                "reason": "No evaluation result available",
                "detail": {},
                "should_update_state": _make_state_update(persistent, None),
            }

        passed = bool(eval_result.get("passed", False))
        score = _safe_float(eval_result.get("score"))
        # goal_threshold is synced from goal.yaml top-level to persistent during sense phase, not hardcoded here
        goal_threshold = _safe_float(persistent.get("goal_threshold"))
        previous_score = _safe_float(persistent.get("previous_score"))

        no_progress_count = int(persistent.get("consecutive_no_progress", 0) or 0)
        invalid_adjust_count = int(persistent.get("consecutive_invalid_adjusts", 0) or 0)

        # ── Target met -> done / wait ──
        # When goal_threshold is None, no hard threshold, rely on passed (avoid score>=None TypeError)
        if passed or (score is not None and goal_threshold is not None and score >= goal_threshold):
            return {
                "decision": "done",
                "next_action": "wait",
                "reason": f"Goal reached: score={score} >= threshold={goal_threshold}",
                "detail": {
                    "score": score,
                    "threshold": goal_threshold,
                    "passed": passed,
                },
                # Reset invalid adjustment count after reaching target (new baseline)
                "should_update_state": {
                    **_make_state_update(persistent, eval_result),
                    "consecutive_no_progress": 0,
                    "consecutive_invalid_adjusts": 0,
                },
            }

        # ── C3 fix: 4 invalid adjustments -> force escalate (overrides other rules) ──
        has_real_history = bool(training_history) and bool(eval_result)
        if has_real_history and (
            no_progress_count >= INVALID_ADJUST_ESCALATE
            or invalid_adjust_count >= INVALID_ADJUST_ESCALATE
        ):
            return {
                "decision": "escalate",
                "next_action": "escalate",
                "reason": (
                    f"ESCALATE: consecutive_no_progress={no_progress_count} "
                    f">= {INVALID_ADJUST_ESCALATE} OR consecutive_invalid_adjusts="
                    f"{invalid_adjust_count} >= {INVALID_ADJUST_ESCALATE} — force escalate"
                ),
                "detail": {
                    "consecutive_invalid_adjusts": invalid_adjust_count,
                    "consecutive_no_progress": no_progress_count,
                    "score": score,
                    "threshold": goal_threshold,
                },
                "should_update_state": _make_state_update(persistent, eval_result),
            }

        # ── Regressed -> rollback ──
        if (
            previous_score is not None
            and score is not None
            and score < previous_score - MIN_IMPROVEMENT
        ):
            return {
                "decision": "rollback",
                "next_action": "rollback",
                "reason": (
                    f"Score regressed: {score:.4f} < previous {previous_score:.4f}"
                ),
                "detail": {
                    "current_score": score,
                    "previous_score": previous_score,
                    "regression": previous_score - score,
                    "rollback_to": persistent.get("previous_checkpoint_id"),
                },
                # Reset no-progress count after rollback (rollback itself is not an invalid adjustment)
                "should_update_state": {
                    **_make_state_update(persistent, eval_result),
                    "consecutive_no_progress": 0,
                },
            }

        # ── Improved but not met -> retrain (adjust hyperparams) ──
        if (
            previous_score is not None
            and score is not None
            and score > previous_score + MIN_IMPROVEMENT
        ):
            return {
                "decision": "continue",
                "next_action": "retrain",
                "reason": (
                    f"Score improved: {previous_score:.4f} -> {score:.4f}, "
                    f"continue adjusting hyperparameters"
                ),
                "detail": {
                    "current_score": score,
                    "previous_score": previous_score,
                    "improvement": score - previous_score,
                    "gap_to_goal": goal_threshold - score,
                },
                # Improvement = reset no-progress count; but still not met, record one invalid adjustment
                "should_update_state": {
                    **_make_state_update(persistent, eval_result),
                    "consecutive_no_progress": 0,
                },
            }

        # ── No progress (flat / score None but previous exists) ──
        # score None = eval failed (no score produced), not "no progress"
        if score is None:
            return {
                "decision": "no_eval",
                "next_action": "wait",
                "reason": "Evaluation produced no score (eval failed) — wait, not no_progress",
                "detail": {"score": None, "previous_score": previous_score},
                "should_update_state": _make_state_update(persistent, eval_result),
            }

        # Accumulate no-progress count and invalid adjustment count
        new_no_progress = no_progress_count + 1
        new_invalid = invalid_adjust_count + 1

        # Keep has_real_history guard to prevent degrade path from false escalation
        has_real_history_now = bool(training_history) and bool(eval_result)
        should_escalate = (
            has_real_history_now
            and (new_no_progress >= INVALID_ADJUST_ESCALATE
                 or new_invalid >= INVALID_ADJUST_ESCALATE)
        )
        if should_escalate:
            return {
                "decision": "escalate",
                "next_action": "escalate",
                "reason": (
                    f"ESCALATE: consecutive_no_progress={new_no_progress} "
                    f">= {INVALID_ADJUST_ESCALATE} OR consecutive_invalid_adjusts="
                    f"{new_invalid} >= {INVALID_ADJUST_ESCALATE} — escalate to human"
                ),
                "detail": {
                    "consecutive_no_progress": new_no_progress,
                    "consecutive_invalid_adjusts": new_invalid,
                    "score": score,
                    "previous_score": previous_score,
                    "threshold": goal_threshold,
                },
                "should_update_state": {
                    **_make_state_update(persistent, eval_result),
                    "consecutive_no_progress": new_no_progress,
                    "consecutive_invalid_adjusts": new_invalid,
                },
            }

        return {
            "decision": "continue",
            "next_action": "retrain",
            "reason": (
                f"No improvement (score={score}, prev={previous_score}); "
                f"attempt #{new_no_progress} of {NO_PROGRESS_ESCALATE}"
            ),
            "detail": {
                "consecutive_no_progress": new_no_progress,
                "consecutive_invalid_adjusts": new_invalid,
                "score": score,
                "previous_score": previous_score,
                "gap_to_goal": (
                    (goal_threshold - score)
                    if (score is not None and goal_threshold is not None)
                    else None
                ),
            },
            "should_update_state": {
                **_make_state_update(persistent, eval_result),
                "consecutive_no_progress": new_no_progress,
                "consecutive_invalid_adjusts": new_invalid,
            },
        }

    except Exception as e:
        # Decision failure must not crash the loop, fallback to wait
        try:
            reason = f"decision exception: {type(e).__name__}: {e}"
        except Exception:
            reason = "decision exception (reason unavailable)"
        return {
            "decision": "error",
            "next_action": "wait",
            "reason": reason,
            "detail": {},
            "should_update_state": _make_state_update(persistent, eval_result),
        }


if __name__ == "__main__":
    # Smoke test: cover all decision paths
    import json

    cases = [
        # 1. Target met
        ({"level": "L1", "passed": True, "score": 0.95},
         [{"run_id": "r1", "score": 0.8}],
         {"goal_threshold": 0.9, "consecutive_no_progress": 0,
          "consecutive_invalid_adjusts": 0,
          "previous_score": 0.8},
         "done"),
        # 2. Regressed
        ({"level": "L1", "passed": False, "score": 0.6},
         [{"run_id": "r1", "score": 0.7}],
         {"goal_threshold": 0.9, "consecutive_no_progress": 0,
          "consecutive_invalid_adjusts": 0,
          "previous_score": 0.7},
         "rollback"),
        # 3. Improved but not met
        ({"level": "L1", "passed": False, "score": 0.8},
         [{"run_id": "r1", "score": 0.7}],
         {"goal_threshold": 0.9, "consecutive_no_progress": 0,
          "consecutive_invalid_adjusts": 0,
         "previous_score": 0.7},
        "continue"),
        # 4. 4 consecutive no-progress + real history -> escalate
        ({"level": "L1", "passed": False, "score": 0.5},
         [{"run_id": "r1", "score": 0.5}, {"run_id": "r2", "score": 0.5}],
         {"goal_threshold": 0.9, "consecutive_no_progress": 3,
          "consecutive_invalid_adjusts": 0,
          "previous_score": 0.5},
        "escalate"),
        # 5. 4 consecutive no-progress but empty training_history -> continue (has_real_history guard)
        ({"level": "L1", "passed": False, "score": 0.5},
         [],
         {"goal_threshold": 0.9, "consecutive_no_progress": 3,
          "consecutive_invalid_adjusts": 0,
          "previous_score": 0.5},
        "continue"),
        # 6. C3: 4 invalid adjustments + real history -> escalate
        ({"level": "L1", "passed": False, "score": 0.5},
         [{"run_id": "r1", "score": 0.5}],
         {"goal_threshold": 0.9, "consecutive_no_progress": 0,
          "consecutive_invalid_adjusts": 4,
          "previous_score": 0.5},
        "escalate"),
        # 7. C3: 4 invalid adjustments but no real history -> continue (has_real_history guard)
        ({"level": "L1", "passed": False, "score": 0.5},
         [],
         {"goal_threshold": 0.9, "consecutive_no_progress": 0,
          "consecutive_invalid_adjusts": 4,
          "previous_score": 0.5},
        "continue"),
        # 8. No evaluation result
        (None, [], {"goal_threshold": 0.9}, "no_eval"),
        # 9. GPU OOM
        ({"level": "L1", "passed": False, "score": 0.5},
         [],
         {"goal_threshold": 0.9, "gpu_oom": True, "previous_score": 0.5},
         "oom"),
    ]

    for eval_r, hist, persistent, expected_decision in cases:
        out = decide_next(eval_r, hist, persistent)
        marker = "OK" if out["decision"] == expected_decision else "FAIL"
        print(f"[{marker}] decision={out['decision']} action={out['next_action']} "
              f"reason={out['reason'][:60]}")
        if marker == "FAIL":
            print(f"       expected decision={expected_decision}")
            print(f"       got: {json.dumps(out, ensure_ascii=False)}")