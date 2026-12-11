"""
gates/deploy.py — deploy canary gate (PRD §2.3 / §P4)

Training meets target -> must pass this gate before deploy. Failure -> rollback, do not go live.

Design:
  - Input: eval result + ollama status + previous baseline score
  - Decision matrix:
      * eval_score < min_score            -> False (below threshold)
      * regression_pct > max_regression   -> False (regression exceeds threshold)
      * ollama unreachable                 -> False (deploy target missing)
      * no baseline                      -> True  (first deploy, needs human confirm via notify)
      * all passed                       -> True  (allow deploy)
  - fail-closed: exception -> (False, "gate_error: <err>") blocks deploy
"""

import logging
from typing import Any, Dict, Optional, Tuple

logger = logging.getLogger("forge.gates.deploy")

# ── Default thresholds ────────────────────────────────────────
DEFAULT_MIN_SCORE = 0.50      # minimum deploy score (aligned with SFBT compliance 0.50)
DEFAULT_MAX_REGRESSION_PCT = 0.05  # 5% regression from baseline triggers circuit break
DEFAULT_CANARY_RATIO = 0.10        # canary traffic ratio (reserved for v2)
DEFAULT_MAX_ERROR_RATE = 0.02      # error rate cap 2% (reserved for v2)
DEFAULT_HOLD_MINUTES = 30          # canary observation period (reserved for v2)


def _validate_thresholds(min_score, max_regression_pct):
    """Schema validation: raise on invalid params instead of silently using defaults."""
    if not (0.0 <= min_score <= 1.0):
        raise ValueError(f"min_score must be in [0,1], got {min_score}")
    if not (0.0 <= max_regression_pct <= 1.0):
        raise ValueError(f"max_regression_pct must be in [0,1], got {max_regression_pct}")


def _load_threshold_from_yaml() -> Dict[str, float]:
    """Read deploy.* thresholds from services.yaml. Returns empty dict on failure."""
    try:
        import os
        import yaml  # type: ignore
        path = os.path.expanduser("~/.forge/config/services.yaml")
        if not os.path.isfile(path):
            return {}
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        d = (data.get("thresholds") or {}).get("deploy") or {}
        out = {}
        for k in ("min_score", "max_regression_pct"):
            if k in d and d[k] is not None:
                try:
                    out[k] = float(d[k])
                except (TypeError, ValueError):
                    pass
        return out
    except Exception:
        return {}


def _get_min_score() -> float:
    """Get minimum deploy score from config or default."""
    cfg = _load_threshold_from_yaml()
    return cfg.get("min_score", DEFAULT_MIN_SCORE)


def _get_max_regression_pct() -> float:
    """Get max regression percentage from config or default."""
    cfg = _load_threshold_from_yaml()
    return cfg.get("max_regression_pct", DEFAULT_MAX_REGRESSION_PCT)


def check(eval_result: Dict[str, Any],
          ollama_status: Dict[str, Any],
          baseline_score: Optional[float] = None,
          min_score: Optional[float] = None,
          max_regression_pct: Optional[float] = None) -> Tuple[bool, str]:
    """Deploy canary check.

    Args:
        eval_result: think.evaluate output {'score': float, 'passed': bool, ...}
        ollama_status: senses.external subset {'available': bool, 'endpoint': str}
        baseline_score: previous production score; None means first deploy
        min_score: explicit override; None -> read from services.yaml
        max_regression_pct: explicit override; None -> read from services.yaml

    Returns:
        (True, reason) allow
        (False, reason) block
    """
    if min_score is None:
        min_score = _get_min_score()
    if max_regression_pct is None:
        max_regression_pct = _get_max_regression_pct()

    # Schema validation (raise on out-of-range instead of silently using defaults)
    # P1-1: threshold out of range -> fail-CLOSED (security risk, cannot silently pass)
    try:
        _validate_thresholds(min_score, max_regression_pct)
    except ValueError as e:
        logger.error(f"deploy gate threshold invalid: {e}")
        return (False, f"gate_error: threshold_invalid: {e}")

    try:
        # 1. ollama reachability
        if not isinstance(ollama_status, dict) or not ollama_status.get("available", False):
            return (False, "deploy_blocked: ollama_unavailable")

        # 2. Eval result (P1-1: invalid eval -> fail-CLOSED, cannot pass dirty eval)
        if not isinstance(eval_result, dict):
            return (False, "gate_error: invalid_eval_result")

        score = eval_result.get("score")
        if score is None:
            return (False, "deploy_blocked: missing_score")

        try:
            score = float(score)
        except (TypeError, ValueError):
            # P1-1: consistent with invalid_eval_result stance, dirty score not allowed
            return (False, "gate_error: non_numeric_score")

        # 3. Absolute threshold
        if score < min_score:
            return (False, f"deploy_blocked: score_{score:.3f}_below_min_{min_score:.3f}")

        # 4. Relative baseline regression detection
        if baseline_score is not None:
            try:
                base = float(baseline_score)
                if base > 0:
                    regression = (base - score) / base
                    if regression > max_regression_pct:
                        return (False,
                                f"deploy_blocked: regression_{regression:.1%}_exceeds_{max_regression_pct:.1%}")
            except (TypeError, ValueError):
                pass
        else:
            # First deploy -> allow but require human confirm (notify layer checks)
            return (True, "deploy_allowed: first_deployment_needs_human_confirm")

        return (True, f"deploy_allowed: score={score:.3f}")

    except Exception as e:
        logger.error(f"deploy gate unexpected error: {e}")
        return (False, f"gate_error: {e}")