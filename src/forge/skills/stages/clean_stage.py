"""stages/clean_stage.py — Stage 4: cleaning (Phase 1: normalization + slicing)

In the §A decision flow, clean = normalize_text + slicing (split by doc_len cap).
Phase 1: normalization only (over-long docs are already filtered in audit),
no semantic slicing yet — Phase 2+ adds RLM semantic_slice (split by embedding_boundary).
"""

from __future__ import annotations
import json
import logging
import os
from typing import Any, Dict, List

from ._common import stage_result, AUDIT_DIR, COPYRIGHT_DIR, CLEAN_DIR, normalize_text

logger = logging.getLogger("forge.stages.clean")


def run(goal_id: str, *, input_dir: str = None) -> Dict[str, Any]:
    """Phase 2.3: input_dir lets callers read from COPYRIGHT_DIR after copyright
    (defaults to AUDIT_DIR for backward compatibility)."""
    try:
        src_dir = input_dir if input_dir else (COPYRIGHT_DIR if os.path.isfile(os.path.join(COPYRIGHT_DIR, f"{goal_id}.jsonl")) else AUDIT_DIR)
        in_path = os.path.join(src_dir, f"{goal_id}.jsonl")
        if not os.path.isfile(in_path):
            return stage_result("clean", ok=False, input_count=0, output_count=0,
                                errors=[{"type": "audit_not_found", "detail": in_path, "recoverable": False}])

        docs: List[Dict[str, Any]] = []
        with open(in_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                docs.append(json.loads(line))

        kept: List[Dict[str, Any]] = []
        for d in docs:
            content = d.get("content", "")
            # No lowercasing (not needed for Chinese), no number placeholder
            # (preserve original information for training)
            cleaned = normalize_text(content, lower=False, num_placeholder=False)
            if not cleaned:
                continue
            d["content"] = cleaned
            d["cleaned_at"] = os.path.basename(in_path)  # trace
            kept.append(d)

        os.makedirs(CLEAN_DIR, exist_ok=True)
        out_path = os.path.join(CLEAN_DIR, f"{goal_id}.jsonl")
        with open(out_path, "w", encoding="utf-8") as f:
            for d in kept:
                f.write(json.dumps(d, ensure_ascii=False) + "\n")

        return stage_result(
            "clean",
            ok=True,
            input_count=len(docs),
            output_count=len(kept),
            cleaned_path=out_path,
        )
    except Exception as e:
        logger.exception("clean stage crashed")
        return stage_result("clean", ok=False, input_count=0, output_count=0,
                            errors=[{"type": "stage_crash", "detail": str(e), "recoverable": False}])
