#!/usr/bin/env python3
"""
think/experience.py — experience retrieval

Queries ~/.forge/experience.db by base_model + goal_metric to find similar past training runs.
Only queries records with quality='valid'.
All paths use try/except, fail-soft, never crash the loop.
"""

from __future__ import annotations

import json
import math
import os
import sqlite3
from typing import Any, Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
_DEFAULT_K = 5
_DB_PATH = os.path.join(os.path.expanduser("~"), ".forge", "experience.db")

# ---------------------------------------------------------------------------
# Helper utilities
# ---------------------------------------------------------------------------

def _normalize_vector(vec: List[float]) -> Optional[List[float]]:
    """Return a unit-normalised copy of *vec* or None if the norm is zero."""
    norm = math.sqrt(sum(x * x for x in vec))
    if norm == 0:
        return None
    return [x / norm for x in norm.__class__([vec[0] / norm])] if False else [x / norm for x in vec]


def _cosine_similarity(a: List[float], b: List[float]) -> float:
    """Compute cosine similarity between two equal-length vectors."""
    if len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def _safe_json_loads(raw: Any) -> Dict[str, Any]:
    """Return an empty dict if *raw* cannot be parsed as JSON."""
    if isinstance(raw, dict):
        return raw
    if raw is None:
        return {}
    try:
        return json.loads(raw)
    except (TypeError, json.JSONDecodeError):
        return {}


_QUERY_CONFIG_KEYS = ("lora_r", "lora_alpha", "lr", "epochs", "batch_size", "max_steps")


def _safe_float(value: Any) -> Optional[float]:
    """Convert value to float, return None on failure."""
    try:
        if value is None:
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def _extract_training_config(status_json: dict) -> Dict[str, float]:
    """Extract numeric query dimensions from the actual goal.training contract."""
    goal = status_json.get("goal") or {}
    training = goal.get("training") or {}
    if not isinstance(training, dict):
        return {}

    values: Dict[str, float] = {}
    for key in _QUERY_CONFIG_KEYS:
        number = _safe_float(training.get(key))
        if number is not None:
            values[key] = number
    return values


def _build_query_vector(training_config: Dict[str, float]) -> Optional[List[float]]:
    """Build a vector from available goal.training dimensions."""
    if not isinstance(training_config, dict) or not training_config:
        return None
    return [training_config[key] for key in _QUERY_CONFIG_KEYS if key in training_config]



# ---------------------------------------------------------------------------
# Core API
# ---------------------------------------------------------------------------

def search_experience(
    status_summary: str,
    status_json: dict,
    k: int = _DEFAULT_K,
) -> List[Dict[str, Any]]:
    """Search experience.db for top-K similar past runs.

    Queries by base_model + goal_metric, only takes quality='valid'.
    All paths use try/except — returns [] as fallback, never crash the loop.

    Consumes status_json keys:
      - goal.base_model (fallback model.production_model)
      - goal.primary_metric (fallback goal.target_metric)
      - goal.training.{lora_r, lora_alpha, lr, epochs, batch_size, max_steps}
      - unavailable vector dimensions degrade to contract-only filtering

    Returns a list of dicts with keys:
      run_id, base_model_id, config, goal_metric, achieved_metric,
      lessons, similarity_score
    """
    # Defensive: never crash on bad input
    if not isinstance(status_json, dict):
        return []

    goal = status_json.get("goal") or {}
    model = status_json.get("model") or {}
    base_model_id: Optional[str] = (
        (goal.get("base_model") if isinstance(goal, dict) else None)
        or (model.get("production_model") if isinstance(model, dict) else None)
    )
    goal_metric: Optional[str] = (
        (goal.get("primary_metric") if isinstance(goal, dict) else None)
        or (goal.get("target_metric") if isinstance(goal, dict) else None)
    )

    if not base_model_id or not goal_metric:
        return []

    training_config = _extract_training_config(status_json)
    query_vec = _build_query_vector(training_config)
    norm_query = _normalize_vector(query_vec) if query_vec is not None else None

    # SQLite retrieval (fail-soft)
    try:
        conn = sqlite3.connect(_DB_PATH, timeout=10.0)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        cursor.execute(
            """
            SELECT run_id, base_model_id, goal_metric, config_json,
                   achieved_metric, lessons, quality
              FROM experiences
             WHERE base_model_id = ?
               AND goal_metric   = ?
               AND quality       = 'valid'
            """,
            (base_model_id, goal_metric),
        )
        rows = cursor.fetchall()
        conn.close()
    except Exception:
        return []

    def _row_record(row: sqlite3.Row, similarity: float) -> Dict[str, Any]:
        """Build a result dict from a SQLite row and similarity score."""
        config = _safe_json_loads(row["config_json"])
        return {
            "run_id": row["run_id"],
            "base_model_id": row["base_model_id"],
            "config": config,
            "goal_metric": row["goal_metric"],
            "achieved_metric": row["achieved_metric"],
            "lessons": row["lessons"],
            "similarity_score": similarity,
        }

    # First retrieval happens before diagnosis; degrade to contract-only filtering when no vector available.
    if norm_query is None:
        return [_row_record(row, 0.0) for row in rows[:k]]

    scored: List[Tuple[dict, float]] = []
    for row in rows:
        config = _safe_json_loads(row["config_json"])
        shared_keys = [key for key in training_config if key in config]
        if not shared_keys:
            scored.append((_row_record(row, 0.0), 0.0))
            continue

        stored_vec = [float(config[key]) for key in shared_keys]
        norm_stored = _normalize_vector(stored_vec)
        if norm_stored is None:
            scored.append((_row_record(row, 0.0), 0.0))
            continue

        query_vec_by_keys = [training_config[key] for key in shared_keys]
        similarity = _cosine_similarity(query_vec_by_keys, stored_vec)
        scored.append((_row_record(row, similarity), similarity))

    scored.sort(key=lambda item: item[1], reverse=True)
    return [record for record, _ in scored[:k]]


# ---------------------------------------------------------------------------
# Entry-point for quick smoke testing
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    dummy_status = {
        "model": {"production_model": None},
        "goal": {
            "base_model": "dummy_model",
            "primary_metric": "dummy_metric",
            "training": {"lora_r": 8, "lora_alpha": 16, "lr": 1e-4, "epochs": 4},
        },
    }
    print(json.dumps(search_experience("test summary", dummy_status, k=3), indent=2))