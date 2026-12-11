"""skills/_pipeline_markers.py — Phase 4 task-level .done resume (architecture §108)

Each stage writes a marker on completion; next run checks markers and skips completed
stages (unless --full forces re-run).

markers directory: ~/.forge/data/training/markers/{goal_id}/{stage}.done
"""

from __future__ import annotations
import os
import json
import time
from typing import Dict, Any, Optional

MARKERS_ROOT = os.path.expanduser("~/.forge/data/training/markers")


def _marker_path(goal_id: str, stage: str) -> str:
    """Build marker file path for a goal+stage."""
    return os.path.join(MARKERS_ROOT, goal_id, f"{stage}.done")


def mark_done(goal_id: str, stage: str, *, result_meta: Optional[Dict[str, Any]] = None) -> str:
    """Mark stage as done, return marker path"""
    path = _marker_path(goal_id, stage)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    meta = {
        "stage": stage,
        "goal_id": goal_id,
        "ts": time.time(),
        "result": result_meta or {},
    }
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False)
    os.replace(tmp, path)
    return path


def is_done(goal_id: str, stage: str) -> bool:
    """Check whether a stage marker exists."""
    return os.path.isfile(_marker_path(goal_id, stage))


def read_marker(goal_id: str, stage: str) -> Optional[Dict[str, Any]]:
    """Read marker metadata; returns None if missing or unparseable."""
    path = _marker_path(goal_id, stage)
    if not os.path.isfile(path):
        return None
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def clear_markers(goal_id: Optional[str] = None, stage: Optional[str] = None) -> int:
    """Delete markers (--full path uses this)"""
    cleared = 0
    if goal_id and stage:
        path = _marker_path(goal_id, stage)
        if os.path.isfile(path):
            os.remove(path); cleared += 1
    elif goal_id:
        d = os.path.join(MARKERS_ROOT, goal_id)
        if os.path.isdir(d):
            for f in os.listdir(d):
                if f.endswith(".done"):
                    os.remove(os.path.join(d, f)); cleared += 1
    else:
        for root, _, files in os.walk(MARKERS_ROOT):
            for f in files:
                if f.endswith(".done"):
                    os.remove(os.path.join(root, f)); cleared += 1
    return cleared


def list_markers(goal_id: str) -> Dict[str, Dict[str, Any]]:
    """List all stage markers under a goal"""
    out = {}
    d = os.path.join(MARKERS_ROOT, goal_id)
    if not os.path.isdir(d):
        return out
    for f in os.listdir(d):
        if f.endswith(".done"):
            stage = f[:-5]
            m = read_marker(goal_id, stage)
            if m is not None:
                out[stage] = m
    return out