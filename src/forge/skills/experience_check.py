"""Read prior runtime anomalies and emit non-blocking pre-training warnings."""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
from typing import Any, Dict, List

from forge.skills.experience_store import DEFAULT_DB_PATH

_MESSAGES = {
    "overfit": "Previous overfitting detected; consider reducing epochs or enabling early stopping",
    "repeat_collapse": "Previous repeat-collapse detected; check whether CoT contains boilerplate",
    "tag_collapse": "Previous tag-collapse detected; check data label distribution",
    "underfit": "Previous underfitting detected; check model capacity or training epochs",
    "eval_loss_trend_up": "Previous eval_loss trend rising; consider early stopping and reducing epochs",
}


def _parse_flags(value: Any) -> List[str]:
    """Parse a JSON list or comma-separated string into a list of flag strings."""
    if not value:
        return []
    try:
        parsed = json.loads(value)
        return [str(item) for item in parsed] if isinstance(parsed, list) else []
    except (TypeError, json.JSONDecodeError):
        return [str(item) for item in str(value).split(",") if item]


def get_experience_warnings(
    task: str,
    db_path: str = DEFAULT_DB_PATH,
) -> List[Dict[str, str]]:
    """Query latest runtime anomaly flags per stage for a task."""
    task_name = str(task or "unknown")
    path = os.path.expanduser(db_path)
    if not os.path.isfile(path):
        return []
    connection = sqlite3.connect(path, timeout=10)
    connection.row_factory = sqlite3.Row
    try:
        table = connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='runtime_experiences'"
        ).fetchone()
        if table is None:
            return []
        rows = connection.execute(
            """SELECT re.stage, re.anomaly_flags, re.timestamp
               FROM runtime_experiences AS re
               JOIN (
                   SELECT stage, MAX(id) AS id
                   FROM runtime_experiences
                   WHERE task = ?
                   GROUP BY stage
               ) AS latest ON latest.id = re.id
               ORDER BY re.timestamp DESC""",
            (task_name,),
        ).fetchall()
    except sqlite3.Error:
        return []
    finally:
        connection.close()

    warnings: List[Dict[str, str]] = []
    for row in rows:
        stage = str(row["stage"] or "unknown")
        for flag in _parse_flags(row["anomaly_flags"]):
            if flag in _MESSAGES:
                warnings.append({"stage": stage, "flag": flag, "message": _MESSAGES[flag]})
    return warnings


def main() -> int:
    """CLI entry: print experience warnings for a task."""
    parser = argparse.ArgumentParser(description="Check historical Forge runtime anomalies")
    parser.add_argument("--task", required=True, help="task identifier")
    parser.add_argument("--db", default=DEFAULT_DB_PATH, help="SQLite experience database")
    parser.add_argument("--json", action="store_true", help="emit JSON warnings")
    args = parser.parse_args()
    warnings = get_experience_warnings(args.task, args.db)
    if args.json:
        print(json.dumps(warnings, ensure_ascii=False))
    else:
        for warning in warnings:
            print(f"[experience:{warning['stage']}] {warning['message']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())