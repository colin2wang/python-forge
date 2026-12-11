"""stages/_common.py — utilities shared by the 5 stages (paths / time / result structure)"""

from __future__ import annotations
import os
import re
import time
import unicodedata
from typing import Any, Dict

PIPELINE_ROOT = os.path.expanduser("~/.forge/data/training")
RAW_DIR = os.path.join(PIPELINE_ROOT, "raw")
DEDUP_DIR = os.path.join(PIPELINE_ROOT, "deduped")
AUDIT_DIR = os.path.join(PIPELINE_ROOT, "audited")
CLEAN_DIR = os.path.join(PIPELINE_ROOT, "cleaned")
COPYRIGHT_DIR = os.path.join(PIPELINE_ROOT, "copyright")
INDEX_DIR = os.path.join(PIPELINE_ROOT, "index")
DB_PATH = os.path.join(PIPELINE_ROOT, "index.sqlite3")
GOAL_DIR = os.path.expanduser("~/.forge/config/goals")


def now_iso() -> str:
    """Current UTC time as an ISO-8601 string (second precision)."""
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime())


def stage_result(stage: str, ok: bool, *, input_count: int = 0, output_count: int = 0,
                 errors=None, warnings=None, **extra) -> Dict[str, Any]:
    """Unified stage return structure (aligned with architecture §H.1 + §F.2 format)"""
    return {
        "stage": stage,
        "ok": ok,
        "input_count": input_count,
        "output_count": output_count,
        "errors": errors or [],
        "warnings": warnings or [],
        **extra,
    }


# §C.2 text normalization recipe
_WS_RE = re.compile(r"\s+")
_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def normalize_text(s: str, *, lower: bool = True, num_placeholder: bool = True) -> str:
    """§C.2: Unicode NFKC + lowercase + number placeholder + whitespace collapse + control-char removal"""
    s = unicodedata.normalize("NFKC", s)
    if lower:
        s = s.lower()
    if num_placeholder:
        s = re.sub(r"\d+", "<NUM>", s)
    s = _CTRL_RE.sub("", s)
    s = _WS_RE.sub(" ", s).strip()
    return s
