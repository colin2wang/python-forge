"""
senses/disk.py — disk usage + cleanup suggestion probe (architecture §F.4)

Returns:
  {
    "available": bool,
    "pipeline_root": str,
    "total_mb": float,
    "by_subdir_mb": {"raw": float, "deduped": float, ...},
    "old_files": [{"path": str, "mtime": float, "size_mb": float, "age_days": float}],
    "can_clean_mb": float,
    "error": None | str
  }
"""

import os
import time
from typing import Dict, Any

PIPELINE_ROOT = os.path.expanduser("~/.forge/data/training")
# Files older than N days are considered old
OLD_THRESHOLD_DAYS = 7


def run_all(*, old_threshold_days: int = OLD_THRESHOLD_DAYS) -> Dict[str, Any]:
    """Scan pipeline directory for disk usage and old file cleanup candidates."""
    empty = {
        "available": False,
        "pipeline_root": PIPELINE_ROOT,
        "total_mb": 0.0,
        "by_subdir_mb": {},
        "old_files": [],
        "can_clean_mb": 0.0,
        "error": None,
    }
    if not os.path.isdir(PIPELINE_ROOT):
        return {**empty, "error": "pipeline_root not found"}

    try:
        now = time.time()
        by_subdir_mb: Dict[str, float] = {}
        old_files = []
        total = 0

        for root, _, files in os.walk(PIPELINE_ROOT):
            rel_root = os.path.relpath(root, PIPELINE_ROOT)
            sub = rel_root.split(os.sep, 1)[0] if rel_root != "." else ""
            for f in files:
                fp = os.path.join(root, f)
                try:
                    sz = os.path.getsize(fp)
                    mt = os.path.getmtime(fp)
                except OSError:
                    continue
                total += sz
                if sub:
                    by_subdir_mb[sub] = by_subdir_mb.get(sub, 0) + sz / 1e6
                age_days = (now - mt) / 86400.0
                if age_days > old_threshold_days:
                    old_files.append({
                        "path": fp,
                        "mtime": mt,
                        "size_mb": round(sz / 1e6, 3),
                        "age_days": round(age_days, 1),
                    })

        # Protect db / model paths — do not clean as old
        PROTECT_SUBSTR = ("index.sqlite3", "/models/")
        old_files = [f for f in old_files
                     if not any(p in f["path"] for p in PROTECT_SUBSTR)]
        can_clean = sum(f["size_mb"] for f in old_files)

        return {
            "available": True,
            "pipeline_root": PIPELINE_ROOT,
            "total_mb": round(total / 1e6, 2),
            "by_subdir_mb": {k: round(v, 2) for k, v in by_subdir_mb.items()},
            "old_files": sorted(old_files, key=lambda f: -f["size_mb"])[:50],  # top 50
            "can_clean_mb": round(can_clean, 2),
            "error": None,
        }
    except Exception as e:
        return {**empty, "error": f"{type(e).__name__}: {e}"}