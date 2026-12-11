"""
senses/data.py — data freshness probe (PRD §3.1)

P1 implemented: queries INSERT timestamps in ~/.forge/data/training/index.sqlite3,
counts new entries in past 24h / quality distribution / stage coverage / dedup stats.
"""

import os
import sqlite3
from typing import Dict, Any

DB_PATH = os.path.expanduser("~/.forge/data/training/index.sqlite3")


def run_all() -> Dict[str, Any]:
    """Data freshness probe.

    Returns:
        {
            "available": bool,
            "new_count": int,
            "newest_created_at": str | None,    # P2 fix (c): for agent freshness comparison (ISO 8601)
            "quality_distribution": {"high": int, "medium": int, "low": int},
            "stage_coverage": {"stage_name": int},
            "dedup_stats": {"unique_hashes": int, "duplicate_count": int},
            "error": None | str
        }
    """
    empty = {
        "available": False,
        "new_count": 0,
        "total_count": 0,
        "newest_created_at": None,
        "quality_distribution": {"high": 0, "medium": 0, "low": 0},
        "stage_coverage": {},
        "dedup_stats": {"unique_hashes": 0, "duplicate_count": 0},
        "error": None,
    }

    if not os.path.isfile(DB_PATH):
        return empty

    try:
        with sqlite3.connect(DB_PATH) as conn:
            cur = conn.cursor()

            cur.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name='training_index'"
            )
            if cur.fetchone() is None:
                return empty

            # New entries in past 24h (exclude NULL created_at)
            cur.execute(
                "SELECT COUNT(*) FROM training_index "
                "WHERE created_at IS NOT NULL "
                "AND created_at >= datetime('now', '-1 day')"
            )
            new_count = cur.fetchone()[0] or 0

            # P2 fix (c): global newest created_at (for agent freshness comparison)
            cur.execute(
                "SELECT MAX(created_at) FROM training_index WHERE created_at IS NOT NULL"
            )
            newest_created_at = cur.fetchone()[0]  # ISO 8601 string or None

            # total_count (total indexed count, for plan to judge data sufficiency)
            cur.execute(
                "SELECT COUNT(*) FROM training_index "
                "WHERE copyright_hold = 0 OR copyright_hold IS NULL"
            )
            total_count = cur.fetchone()[0] or 0

            # Quality distribution (exclude NULL quality_score)
            cur.execute(
                "SELECT CASE WHEN quality_score >= 0.8 THEN 'high' "
                "            WHEN quality_score >= 0.5 THEN 'medium' "
                "            ELSE 'low' END AS q, COUNT(*) "
                "FROM training_index WHERE quality_score IS NOT NULL GROUP BY q"
            )
            qdist = {"high": 0, "medium": 0, "low": 0}
            for q, c in cur.fetchall():
                if q in qdist:
                    qdist[q] = c

            # Stage coverage (NULL stage as separate bucket 'unknown')
            cur.execute(
                "SELECT COALESCE(stage, 'unknown') AS stage, COUNT(*) "
                "FROM training_index GROUP BY stage"
            )
            stage_cov = {s: c for s, c in cur.fetchall() if s is not None}

            # Dedup: prefer normalized_hash (Phase 1+), fallback to old hash field
            cur.execute("PRAGMA table_info(training_index)")
            cols = [r[1] for r in cur.fetchall()]
            hash_col = "normalized_hash" if "normalized_hash" in cols else ("hash" if "hash" in cols else None)
            if hash_col:
                cur.execute(f"SELECT COUNT(DISTINCT {hash_col}), COUNT(*) FROM training_index")
                u, t = cur.fetchone()
                unique = u or 0
                total = t or 0
                dup = max(total - unique, 0)
                dedup = {"unique_hashes": unique, "duplicate_count": dup}
            else:
                dedup = {"unique_hashes": 0, "duplicate_count": 0}

            return {
                "available": True,
                "new_count": new_count,
                "total_count": total_count,
                "newest_created_at": newest_created_at,
                "quality_distribution": qdist,
                "stage_coverage": stage_cov,
                "dedup_stats": dedup,
                "error": None,
            }
    except (sqlite3.OperationalError, OSError) as e:
        return {
            "available": False,
            "new_count": 0,
            "total_count": 0,
            "newest_created_at": None,
            "quality_distribution": {"high": 0, "medium": 0, "low": 0},
            "stage_coverage": {},
            "dedup_stats": {"unique_hashes": 0, "duplicate_count": 0},
            "error": str(e),
        }


if __name__ == "__main__":
    import json
    print(json.dumps(run_all(), indent=2, ensure_ascii=False))