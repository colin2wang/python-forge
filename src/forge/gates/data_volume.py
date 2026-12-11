"""
gates/data_volume.py — data volume gate (PRD §3.7)

New data < data_min_new -> skip training, continue collecting
Threshold source: services.yaml: thresholds.data_min_new (default 500)

F2 implementation: prefers senses_data_status['new_count'] (P3 probe),
fallback delegates to skills/train._check_data_volume (disk scan).
"""

import logging
import os
import sys
from typing import Any, Dict, Optional, Tuple

logger = logging.getLogger("forge.gates.data_volume")

# ── Path constants ─────────────────────────────────────────────
_SERVICES_YAML = os.path.expanduser("~/.forge/config/services.yaml")
_DEFAULT_MIN_NEW = 500


def _load_min_new_from_yaml() -> Optional[int]:
    """Read thresholds.data_min_new from services.yaml. Returns None on failure."""
    try:
        import yaml  # type: ignore
    except ImportError:
        return None
    if not os.path.isfile(_SERVICES_YAML):
        return None
    try:
        with open(_SERVICES_YAML, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        th = raw.get("thresholds") or {}
        v = th.get("data_min_new")
        return int(v) if v is not None else None
    except Exception as e:
        logger.warning(f"load data_min_new from yaml failed: {e}")
        return None


def _resolve_min_new(min_new: Optional[int]) -> int:
    """Resolve min_new priority: explicit param > services.yaml > default 500."""
    if min_new is not None:
        try:
            return int(min_new)
        except (TypeError, ValueError):
            pass
    yaml_v = _load_min_new_from_yaml()
    if yaml_v is not None:
        return yaml_v
    return _DEFAULT_MIN_NEW


def _check_via_disk(min_new: int) -> Tuple[bool, str]:
    """Fallback: delegate to skills/train._check_data_volume to scan disk jsonl."""
    try:
        sys.path.insert(0, os.path.expanduser("~/.forge"))
        from forge.skills.train import _check_data_volume  # type: ignore
        return _check_data_volume(min_new)
    except Exception as e:
        logger.warning(f"fallback _check_data_volume failed: {e}")
        return True, f"gate_disabled: {e}"


# ── Public contract ─────────────────────────────────────────────

def check(
    senses_data_status: Dict[str, Any],
    min_new: Optional[int] = None,
) -> Tuple[bool, str]:
    """Data volume gate (PRD §3.7).

    Args:
        senses_data_status: senses.data.run_all() output
            {'available': bool, 'new_count': int, ...}
        min_new: explicit override threshold; None -> read from services.yaml (default 500)

    Returns:
        (True, 'ok: <n> >= <min>') / (False, 'data_insufficient: <n> < <min>')
        / (False, 'data_probe_unavailable') / (True, 'gate_disabled: <err>')
    """
    threshold = _resolve_min_new(min_new)

    try:
        if not isinstance(senses_data_status, dict):
            return True, f"gate_disabled: status not dict ({type(senses_data_status).__name__})"

        # Probe unavailable -> strict block (no data -> cannot train)
        if not senses_data_status.get("available", False):
            # Fallback: try disk scan once, pass if real data exists
            disk_ok, disk_msg = _check_via_disk(threshold)
            if disk_ok:
                return True, f"ok (disk fallback): {disk_msg}"
            return False, f"data_probe_unavailable (disk: {disk_msg})"

        # Prefer total_count (total indexed count), fallback to new_count (24h new)
        raw_count = senses_data_status.get("total_count")
        if raw_count is None:
            raw_count = senses_data_status.get("new_count", 0)
        try:
            data_count = int(raw_count)
        except (TypeError, ValueError):
            return True, f"gate_disabled: bad data count ({raw_count!r})"

        if data_count >= threshold:
            return True, f"ok: {data_count} >= {threshold}"

        return False, f"data_insufficient: {data_count} < {threshold}"

    except Exception as e:
        logger.warning(f"data_volume check exception: {e}")
        return True, f"gate_disabled: {e}"


# ── CLI smoke ──────────────────────────────────────────

if __name__ == "__main__":  # pragma: no cover
    print("--- gates/data_volume smoke ---")
    print("pass (600>=500):", check({"new_count": 600, "available": True}))
    print("fail (200<500):", check({"new_count": 200, "available": True}))
    print("unavail (probe off):", check({"new_count": 0, "available": False}))
    print("empty ({}):", check({}))
    print("override (300, min=100):", check({"new_count": 300, "available": True}, min_new=100))