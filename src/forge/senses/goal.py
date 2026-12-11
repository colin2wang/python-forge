"""
senses/goal.py — goal gap probe (PRD §3.1)

P1 implemented: reads config/goals/<agent.yaml goal.default_path> + metrics.jsonl,
computes current value + gap + weighted total gap + trend for each target.

Change log:
  2026-07-17: previously hardcoded sfbt_v10.yaml, now reads goal.default_path from ~/.forge/config/agent.yaml.
"""

import json
import os
from collections import deque
from typing import Dict, Any, List, Optional

import yaml

AGENT_YAML = os.path.expanduser("~/.forge/config/agent.yaml")
GOAL_PATH = os.path.expanduser("~/.forge/config/goals/sfbt_v10.yaml")  # fallback
METRICS_PATH = os.path.expanduser("~/.forge/metrics.jsonl")

PLACEHOLDER = -1.0


def _resolve_goal_path() -> str:
    """Read goal.default_path from agent.yaml, fallback to hardcoded path."""
    if os.path.isfile(AGENT_YAML):
        try:
            with open(AGENT_YAML, "r", encoding="utf-8") as f:
                cfg = yaml.safe_load(f) or {}
            path = (cfg.get("goal") or {}).get("default_path")
            if path:
                return os.path.expanduser(path)
        except Exception:
            pass
    return GOAL_PATH


def _clamp(v: float, lo: float = 0.0, hi: float = 1.0) -> float:
    """Clamp value to [lo, hi] range."""
    return max(lo, min(hi, v))


def _load_goal() -> Optional[Dict[str, Any]]:
    """Load goal YAML config. Returns None if not found."""
    path = _resolve_goal_path()
    if not os.path.isfile(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _load_recent_metrics(n: int = 5) -> List[Dict[str, Any]]:
    """Load last n entries from metrics.jsonl. Returns empty list on failure."""
    if not os.path.isfile(METRICS_PATH):
        return []
    try:
        with open(METRICS_PATH, "r", encoding="utf-8") as f:
            tail = list(deque(f, maxlen=n))
    except Exception:
        return []
    out: List[Dict[str, Any]] = []
    for line in tail:
        line = line.strip()
        if not line:
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return out


def _latest_value(metrics: List[Dict[str, Any]], key: str) -> Optional[float]:
    """Find the most recent metric entry containing key's value.

    Supports nested metrics dict (new format), where key may be
    at m['metrics']['key'] instead of top level.
    """
    for m in reversed(metrics):
        # Top-level key (old format)
        if key in m and isinstance(m[key], (int, float)):
            return float(m[key])
        # Nested metrics dict (new format)
        nested = m.get("metrics")
        if isinstance(nested, dict) and key in nested and isinstance(nested[key], (int, float)):
            return float(nested[key])
    return None


def _gap_pct(target: float, current: float) -> float:
    """Compute gap percentage between target and current, clamped to [0,1]."""
    if target == 0:
        return 0.0
    g = (target - current) / target
    return _clamp(g, 0.0, 1.0)


def _trend_from_history(history: List[float]) -> str:
    """Determine trend from gap history: converging / diverging / plateau."""
    if len(history) < 2:
        return "unknown"
    first, last = history[0], history[-1]
    eps = 1e-3
    if last < first - eps:
        return "converging"
    if last > first + eps:
        return "diverging"
    return "plateau"


def run_all() -> Dict[str, Any]:
    """Goal gap probe.

    Returns:
        {
            "available": bool,
            "goal_id": None | str,
            "targets": {
                "sfbt_compliance": {"current", "target", "gap_pct", "weight"},
                "anti_sfbt_rate":  {...},
                "avg_length":      {"current", "target_min", "target_max", "in_range", "weight"}
            },
            "gap_weighted": None | float,
            "trend": "unknown" | "converging" | "diverging" | "plateau",
            "error": None | str
        }
    """
    try:
        goal = _load_goal()
        if not goal:
            return {
                "available": False,
                "goal_id": None,
                "targets": {},
                "gap_weighted": None,
                "trend": "unknown",
                "error": "goal yaml not found or empty",
            }

        # task_id is the single source of truth, goal_id/id are backward-compatible fallbacks
        goal_id = goal.get("task_id") or goal.get("goal_id") or goal.get("id") or os.path.basename(_resolve_goal_path()).replace(".yaml", "") or "unknown"
        metrics = _load_recent_metrics(5)

        targets_cfg: Dict[str, Any] = goal.get("targets", {}) or {}
        targets_out: Dict[str, Any] = {}
        weighted_sum = 0.0
        weight_total = 0.0
        gap_history: List[float] = []

        for name, spec in targets_cfg.items():
            if not isinstance(spec, dict):
                continue
            raw_weight = spec.get("weight", 0.0)
            if not isinstance(raw_weight, (int, float)):
                import warnings
                warnings.warn(f"goal[{name}]: non-numeric weight {raw_weight!r}, skipped")
                continue
            weight = float(raw_weight)
            current = _latest_value(metrics, name)

            # avg_length is range-type — supports two yaml forms:
            #   Form A: target_min / target_max flat in spec
            #   Form B: target: {min: ..., max: ...} nested
            tmin_raw = None
            tmax_raw = None
            if "target_min" in spec and "target_max" in spec:
                tmin_raw = spec["target_min"]
                tmax_raw = spec["target_max"]
            elif isinstance(spec.get("target"), dict):
                tgt = spec["target"]
                tmin_raw = tgt.get("min")
                tmax_raw = tgt.get("max")

            if tmin_raw is not None and tmax_raw is not None:
                tmin = float(tmin_raw)
                tmax = float(tmax_raw)
                in_range = None
                if current is not None and tmin <= tmax:  # prevent placeholder
                    in_range = bool(tmin <= current <= tmax)
                targets_out[name] = {
                    "current": current if current is not None else PLACEHOLDER,
                    "target_min": tmin,
                    "target_max": tmax,
                    "in_range": in_range if in_range is not None else False,
                    "weight": weight,
                }
                # Range type: gap=0 if in range, else estimated deviation (simplified: 1.0)
                if current is not None and weight > 0:
                    if tmin <= current <= tmax:
                        gap = 0.0
                    else:
                        gap = 1.0
                    weighted_sum += gap * weight
                    weight_total += weight
                    gap_history.append(gap)
                continue

            # Single-value type (sfbt_compliance / anti_sfbt_rate)
            target = spec.get("target", PLACEHOLDER)
            target_v = float(target) if target is not None else PLACEHOLDER
            cur_v = current if current is not None else PLACEHOLDER
            if target_v == PLACEHOLDER or cur_v == PLACEHOLDER:
                # Not filled or no current value
                targets_out[name] = {
                    "current": cur_v,
                    "target": target_v,
                    "gap_pct": None,
                    "weight": weight,
                }
                continue

            gp = _gap_pct(target_v, cur_v)
            if not isinstance(gp, (int, float)):
                import warnings
                warnings.warn(f"goal[{name}]: non-numeric gap_pct {gp!r}, skipped in weighted sum")
                targets_out[name] = {
                    "current": cur_v,
                    "target": target_v,
                    "gap_pct": None,
                    "weight": weight,
                }
                continue
            targets_out[name] = {
                "current": cur_v,
                "target": target_v,
                "gap_pct": gp,
                "weight": weight,
            }
            if weight > 0:
                weighted_sum += gp * weight
                weight_total += weight
                gap_history.append(gp)

        gap_weighted = (weighted_sum / weight_total) if weight_total > 0 else None
        trend = _trend_from_history(gap_history)

        return {
            "available": True,
            "goal_id": str(goal_id) if goal_id else None,
            "goal_yaml_path": _resolve_goal_path(),  # Phase 1: let agent._step_plan_collection find it
            "training": goal.get("training", {}),  # expose training sub-section for data_min_new
            "targets": targets_out,
            # Expose goal-2.0 top-level decision fields for decide.goal_threshold
            "primary_metric": goal.get("primary_metric"),
            "base_model": goal.get("base_model"),
            "goal_threshold": goal.get("goal_threshold"),
            "gap_weighted": gap_weighted,
            "trend": trend,
            "error": None,
        }
    except Exception as e:
        return {
            "available": False,
            "goal_id": None,
            "targets": {},
            "gap_weighted": None,
            "trend": "unknown",
            "error": str(e),
        }


if __name__ == "__main__":
    import json
    print(json.dumps(run_all(), indent=2, ensure_ascii=False))