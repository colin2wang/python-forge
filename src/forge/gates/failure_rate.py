"""
gates/failure_rate.py — failure rate gate + oscillation detection (PRD §3.7, C3 fix)

Two-stage judgment:
  (1) consecutive_failures >= escalate_after -> escalate to human
  (2) any critical metric oscillating (is_flapping) -> escalate to human

Thresholds read from config/services.yaml:
  - thresholds.failure_escalate_after (default 3)
  - thresholds.flapping_escalate_streak (default 4)
  - thresholds.flapping_window (default 3, context doc only)
"""

import os
from typing import Tuple, Dict, Any, Optional

import yaml


_DEFAULT_ESCALATE_AFTER = 3
_DEFAULT_FLAPPING_STREAK = 4
_SERVICES_YAML = os.path.expanduser("~/.forge/config/services.yaml")


def _load_thresholds() -> tuple[int, int]:
    """Read thresholds from services.yaml, fallback to defaults on failure."""
    try:
        with open(_SERVICES_YAML, "r") as f:
            cfg = yaml.safe_load(f) or {}
        thresholds = cfg.get("thresholds", {}) or {}
        esc = int(thresholds.get("failure_escalate_after", _DEFAULT_ESCALATE_AFTER))
        flap = int(thresholds.get("flapping_escalate_streak", _DEFAULT_FLAPPING_STREAK))
        return esc, flap
    except (OSError, IOError, ValueError, TypeError):
        return _DEFAULT_ESCALATE_AFTER, _DEFAULT_FLAPPING_STREAK


def check(
    persistent_state: Dict[str, Any],
    escalate_after: Optional[int] = None,
    flapping_streak: Optional[int] = None,
) -> Tuple[bool, str]:
    """Failure rate gate + oscillation detection (C3).

    Args:
        persistent_state: persistent state dict, must contain:
            - consecutive_failures (int): consecutive failure count
            - is_flapping (bool): whether oscillation detected (caller responsible for detection)
              or flapping_flags (dict[str, bool]): per-key oscillation flags
        escalate_after: consecutive failure escalation threshold, None -> read from services.yaml
        flapping_streak: oscillation escalation threshold, None -> read from services.yaml (doc only)

    Returns:
        (True, "ok")  pass
        (False, "consecutive_failures: N >= M")  consecutive failures exceed threshold
        (False, "flapping_detected: <key>")  oscillation detected
        (True, "gate_disabled: <err>")  exception fallback: does not block training
    """
    try:
        # 1. Resolve thresholds
        if escalate_after is None or flapping_streak is None:
            default_esc, default_flap = _load_thresholds()
        if escalate_after is None:
            escalate_after = default_esc
        if flapping_streak is None:
            flapping_streak = default_flap

        # 2. Consecutive failure detection
        consec = int(persistent_state.get("consecutive_failures", 0) or 0)
        if consec >= escalate_after:
            return False, f"consecutive_failures: {consec} >= {escalate_after}"

        # 3. Oscillation detection — compatible with two dict shapes
        # 3a. Old shape: is_flapping: bool (global flag)
        if "is_flapping" in persistent_state:
            if bool(persistent_state.get("is_flapping")):
                return False, "flapping_detected"

        # 3b. New shape: flapping_flags: dict[str, bool] (per-key flags)
        flags = persistent_state.get("flapping_flags") or {}
        if isinstance(flags, dict):
            for key, is_flapping in flags.items():
                if is_flapping:
                    return False, f"flapping_detected: {key}"

        return True, "ok"

    except Exception as e:
        # Fallback: gate self-failure does not block training, just log
        return True, f"gate_disabled: {type(e).__name__}: {e}"