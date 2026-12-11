"""Record evaluation experience (best-effort, append-only, never blocks eval).

Background
----------
``skills/evaluate.py`` imports ``record_evaluation_experience`` to log each
evaluation run's headline metrics + predicted tags for offline analysis.
The function is the persistence half of the experience-store feature.

Design constraints
------------------
* Must never raise. The call site in evaluate.py wraps the call in
  ``try/except Exception`` anyway, but we also swallow errors here so a
  write failure (disk full, permission, weird path) does not crash the
  evaluate loop and break the parent forge timer.
* Append-only JSONL. One file per task under
  ``~/.forge/notes/experience/<task>.jsonl`` so logs are easy to grep,
  tail, and rotate. No DB, no schema migration, no global lock.
* Configurable directory via ``FORGE_EXPERIENCE_DIR`` env var so tests
  can point at a tmp path without touching the real notes tree.

Version
-------
Created 2026-09-15 to unblock forge loop (Spec26 follow-up). See
``~/.forge/notes/Forge_*_result-20260915.md`` for context.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Iterable

_DEFAULT_DIR = Path(
    os.environ.get(
        "FORGE_EXPERIENCE_DIR",
        str(Path.home() / ".forge" / "notes" / "experience"),
    )
)


def record_evaluation_experience(
    *,
    task: str,
    data_hash: str | None,
    recall: float,
    parse_ok: float,
    tag_match: float,
    predicted_tags: Iterable[str] | None,
    source_run_id: str | None,
) -> dict[str, Any]:
    """Append one evaluation record to ``<dir>/<task>.jsonl``.

    Returns a small status dict that ``evaluate.py`` surfaces as
    ``out["experience_record"]``. The shape mirrors what the call site
    already expects::

        {"written": True,  "path": ".../<task>.jsonl", "bytes_appended": N}
        {"written": False, "error": "<ExceptionClass>: <msg>"}

    The function intentionally catches **all** exceptions so a recording
    failure cannot break the eval loop.
    """
    record = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "task": task,
        "data_hash": data_hash,
        "recall": float(recall) if recall is not None else 0.0,
        "parse_ok": float(parse_ok) if parse_ok is not None else 0.0,
        "tag_match": float(tag_match) if tag_match is not None else 0.0,
        "predicted_tags": list(predicted_tags or []),
        "source_run_id": source_run_id,
    }
    line = json.dumps(record, ensure_ascii=False) + "\n"
    try:
        _DEFAULT_DIR.mkdir(parents=True, exist_ok=True)
        safe_task = "".join(
            ch if ch.isalnum() or ch in "-_." else "_" for ch in str(task or "")
        )[:80] or "unknown"
        path = _DEFAULT_DIR / f"{safe_task}.jsonl"
        with path.open("a", encoding="utf-8") as fh:
            fh.write(line)
        return {
            "written": True,
            "path": str(path),
            "bytes_appended": len(line.encode("utf-8")),
        }
    except Exception as exc:  # noqa: BLE001 - intentional broad catch
        return {
            "written": False,
            "error": f"{type(exc).__name__}: {exc}",
        }
