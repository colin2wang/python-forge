"""metric_registry — metric registry (P0 contract frozen, FIX-B)

Solves the "evaluator output key does not intersect with goal target name" problem
(e.g. evaluator produces cand_drift, goal queries hook_strength). This table is the
sole eval_output_key -> goal_target_name mapping.
Threshold does not participate in pass/fail judgment; the only pass/fail threshold
comes from goal.yaml.
"""
from __future__ import annotations

import os
import sqlite3
from typing import Dict, List, Optional, Tuple

DB_PATH = os.path.expanduser("~/.forge/metric_registry.db")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS metric_registry (
  metric_id TEXT PRIMARY KEY,        -- calculator key = goal target name (e.g. hook_strength)
  direction TEXT NOT NULL,           -- max|min|range
  -- threshold removed: this table does not participate in pass/fail; goal.yaml is the sole threshold source
  evaluator_version TEXT,            -- C4 version lock
  task_family TEXT,
  eval_output_key TEXT,              -- evaluator output key (e.g. cand_drift / topic_drift)
  goal_target_name TEXT,             -- goal.yaml target name (e.g. hook_strength)
  description TEXT
);
"""

# Short drama SLM metric registry (P0 initial seed, to be extended by GoalSetter/Evaluator)
_SEED = [
    ("hook_strength", "max", "v1", "text_generation", "topic_drift", "hook_strength", "Hook strength (LLM judge)"),
    ("twist_logic", "max", "v1", "text_generation", "topic_drift", "twist_logic", "Twist logic validity"),
    ("satisfaction_density", "max", "v1", "text_generation", "topic_drift", "satisfaction_density", "Satisfaction density (rule-based)"),
    ("character_consistency", "max", "v1", "text_generation", "topic_drift", "character_consistency", "Character consistency (4-way consensus)"),
    ("dialogue_vividness", "max", "v1", "text_generation", "topic_drift", "dialogue_vividness", "Dialogue vividness"),
]


def init_db(path: str = DB_PATH) -> None:
    """Create table + seed initial metrics."""
    with sqlite3.connect(path) as conn:
        conn.execute(_SCHEMA)
        conn.executemany(
            "INSERT OR REPLACE INTO metric_registry "
            "(metric_id, direction, evaluator_version, task_family, "
            " eval_output_key, goal_target_name, description) VALUES (?,?,?,?,?,?,?)",
            _SEED,
        )


def get_mapping(goal_target_name: str, path: str = DB_PATH) -> Optional[str]:
    """Look up goal target name -> evaluator output key mapping."""
    if not os.path.isfile(path):
        return None
    with sqlite3.connect(path) as conn:
        row = conn.execute(
            "SELECT eval_output_key FROM metric_registry WHERE goal_target_name=?",
            (goal_target_name,),
        ).fetchone()
    return row[0] if row else None


def get_direction(metric_id: str, path: str = DB_PATH) -> Optional[str]:
    """Look up metric direction (max/min/range), used for warm-start dual guards."""
    if not os.path.isfile(path):
        return None
    with sqlite3.connect(path) as conn:
        row = conn.execute(
            "SELECT direction FROM metric_registry WHERE metric_id=?", (metric_id,)
        ).fetchone()
    return row[0] if row else None


if __name__ == "__main__":
    init_db()
    print("metric_registry initialized, mapping table:")
    for metric_id, _, _, _, _, eval_key, goal_name, desc in _SEED:
        print(f"  {goal_name} <- {eval_key} ({metric_id}, {desc})")