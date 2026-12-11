"""stages/cleanup.py — Phase 4.3 automatic disk cleanup (architecture §F.4)

Policy:
  - dry_run=True by default; only returns the list of files that would be deleted
  - The caller (collect.py / CLI) must pass dry_run=False explicitly to actually delete
  - Protected paths: index.sqlite3, /models/, agent.state, training.pid

§F.5 risk mitigation:
  - Per-file try/except so a single failure does not affect other files
  - Re-verify file mtime > threshold before deleting (TOCTOU guard for active files)
  - Small sleep between batched deletes to avoid IO spikes
"""

from __future__ import annotations
import logging
import os
import time
from typing import Any, Dict, List

from ._common import stage_result

logger = logging.getLogger("forge.stages.cleanup")

# Default age threshold (days)
DEFAULT_THRESHOLD_DAYS = 7

# Protected paths (substring match)
PROTECT_SUBSTR: List[str] = (
    "index.sqlite3",
    "/models/",
    "agent.state",
    "training.pid",
    "notify_history.jsonl",
)


def _disk_probe(old_threshold_days: int):
    """Collect old-file candidates via the forge.senses disk probe."""
    from forge.senses.disk import run_all
    return run_all(old_threshold_days=old_threshold_days)


def run(*, dry_run: bool = True, old_threshold_days: int = DEFAULT_THRESHOLD_DAYS,
        max_delete: int = 100) -> Dict[str, Any]:
    """Scan + (optionally) delete old files.

    Args:
        dry_run: True reports only, False actually deletes (default True)
        old_threshold_days: files with mtime older than N days count as old
        max_delete: max files to delete per run (misfire guard)

    Returns:
        stage_result dict with deleted_files / skipped_files / disk_freed_mb
    """
    try:
        probe = _disk_probe(old_threshold_days)
        if not probe.get("available"):
            return stage_result("cleanup", ok=False, input_count=0, output_count=0,
                                errors=[{"type": "disk_probe_failed",
                                          "detail": probe.get("error", "?"),
                                          "recoverable": False}])

        candidates: List[Dict[str, Any]] = probe.get("old_files", [])[:max_delete]
        # Second-pass protection filter
        candidates = [f for f in candidates
                      if not any(p in f["path"] for p in PROTECT_SUBSTR)]

        deleted_files: List[Dict[str, Any]] = []
        skipped_files: List[Dict[str, Any]] = []

        if not dry_run:
            for f in candidates:
                fp = f["path"]
                try:
                    mt_now = os.path.getmtime(fp)
                except OSError as e:
                    skipped_files.append({"path": fp, "reason": f"stat_failed: {e}"})
                    continue
                # TOCTOU guard
                if (time.time() - mt_now) / 86400.0 < old_threshold_days:
                    skipped_files.append({"path": fp, "reason": "became_active"})
                    continue
                try:
                    os.remove(fp)
                    deleted_files.append({"path": fp, "size_mb": f["size_mb"]})
                    # Scheduler yield
                    time.sleep(0.02)
                except Exception as e:
                    skipped_files.append({"path": fp, "reason": f"{type(e).__name__}: {e}"})

        disk_freed_mb = sum(f["size_mb"] for f in deleted_files)
        return stage_result(
            "cleanup",
            ok=True,
            input_count=len(candidates),
            output_count=len(deleted_files),
            dry_run=dry_run,
            candidates=candidates,
            deleted_files=deleted_files,
            skipped_files=skipped_files,
            disk_freed_mb=round(disk_freed_mb, 2),
            thresholds={"old_threshold_days": old_threshold_days},
        )
    except Exception as e:
        logger.exception("cleanup stage crashed")
        return stage_result("cleanup", ok=False, input_count=0, output_count=0,
                            errors=[{"type": "stage_crash", "detail": str(e), "recoverable": False}])
