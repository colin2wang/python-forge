"""stages/content_check.py — Phase 4 post-training originality gate (architecture §F.5)

Simplified version (actual offline post-training analysis, not embedded in the training loop):
  - Reads audit-cleared text
  - Computes per-doc n-gram uniqueness ratio (unique k-gram / total k-gram)
  - Flags repeated_narrative passages (the same 50-gram appearing >= 3 times
    within a doc = memorization candidate)
  - Does not modify data, only produces a report
    (written to ~/.forge/data/training/content_check_{goal_id}.json)

§F.5 risk mitigation:
  - Fails safe (empty report)
  - Long docs only take the head (first 5000 chars, avoiding OOM on large docs)
"""

from __future__ import annotations
import json
import logging
import os
import time
from collections import Counter
from typing import Any, Dict, List

from ._common import AUDIT_DIR

logger = logging.getLogger("forge.stages.content_check")

REPEAT_NGRAM_K = 50
HEAD_CHARS = 5000
HIGH_REPETITION_THRESHOLD = 3  # k-gram repeated >= 3 times within a doc -> flagged


def _ngram_repetition_count(text: str, k: int = REPEAT_NGRAM_K) -> Dict[str, int]:
    """Return dict[k-gram_first12char] -> count, keeping only entries appearing >= 2 times."""
    text = text[:HEAD_CHARS]
    if len(text) < k:
        return {}
    counter: Counter = Counter()
    for i in range(len(text) - k + 1):
        gram = text[i:i + k]
        counter[gram] += 1
    return {g: c for g, c in counter.items() if c >= 2}


def run(goal_id: str) -> Dict[str, Any]:
    """Analyze audited docs for n-gram uniqueness and memorization candidates.

    Writes a JSON report to ~/.forge/data/training/content_check_<goal_id>.json;
    never modifies the data itself.
    """
    try:
        in_path = os.path.join(AUDIT_DIR, f"{goal_id}.jsonl")
        out_path = os.path.expanduser(f"~/.forge/data/training/content_check_{goal_id}.json")

        if not os.path.isfile(in_path):
            return {
                "ok": False,
                "stage": "content_check",
                "input_count": 0,
                "output_count": 0,
                "errors": [{"type": "audit_not_found", "detail": in_path, "recoverable": False}],
            }

        started = time.time()
        flagged: List[Dict[str, Any]] = []
        total_ngram_uniqueness = 0.0
        n_docs = 0

        with open(in_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                d = json.loads(line)
                content = d.get("content", "")
                if not content or len(content) < REPEAT_NGRAM_K * 2:
                    continue
                n_docs += 1
                # uniqueness
                grams = {content[i:i + REPEAT_NGRAM_K] for i in range(len(content) - REPEAT_NGRAM_K + 1)}
                uniqueness = len(grams) / max(len(content) - REPEAT_NGRAM_K + 1, 1)
                total_ngram_uniqueness += uniqueness

                # high repetition
                reps = _ngram_repetition_count(content)
                high = {g: c for g, c in reps.items() if c >= HIGH_REPETITION_THRESHOLD}
                if high:
                    flagged.append({
                        "doc_id": d.get("doc_id"),
                        "url": d.get("url"),
                        "uniqueness": round(uniqueness, 4),
                        "high_rep_count": len(high),
                        "max_reps": max(high.values()),
                    })

        avg_uniqueness = round(total_ngram_uniqueness / max(n_docs, 1), 4)
        report = {
            "ok": True,
            "stage": "content_check",
            "goal_id": goal_id,
            "n_docs_analyzed": n_docs,
            "avg_ngram_uniqueness": avg_uniqueness,
            "flagged_count": len(flagged),
            "flagged_docs": flagged[:50],  # top 50
            "thresholds": {
                "ngram_k": REPEAT_NGRAM_K,
                "high_repetition_threshold": HIGH_REPETITION_THRESHOLD,
            },
            "duration_s": round(time.time() - started, 2),
            "ts": time.time(),
        }

        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)

        return report
    except Exception as e:
        logger.exception("content_check stage crashed")
        return {
            "ok": False,
            "stage": "content_check",
            "input_count": 0,
            "output_count": 0,
            "errors": [{"type": "stage_crash", "detail": str(e), "recoverable": False}],
        }
