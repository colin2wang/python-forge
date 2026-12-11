"""stages/copyright_stage.py — Stage 4: three-layer copyright gate (Phase 2.3)

§E.1 three-layer fail-closed:
  - L1 source-license: source.license ∈ ALLOWED_LICENSES whitelist
  - L2 text-watermark: explicit "no redistribution without permission" / "all rights
    reserved" style watermarks in the document -> reject
  - L3 length-match: document length < SOURCE_MIN_LENGTH (chars) -> reject (guards
    against chunk fragments)

§E.2 default whitelist: public_domain, cc-by, cc-by-sa, cc0, mit, apache-2.0,
    proprietary_owned (self-written content also passes — via goal.author_owns +
    source self-attestation)

§F.5 risk mitigation:
  - Any L1/L2/L3 fail-closed -> no training
  - Watermarks use a sensitive-string list; false positives are rare (writer raw
    text rarely contains such watermarks)
  - The default whitelist includes `goal_owned`, i.e. sources flagged as owned
    via goal.yaml
"""

from __future__ import annotations
import glob
import json
import logging
import os
import re
import sys
from typing import Any, Dict, List, Set

from ._common import stage_result, AUDIT_DIR, COPYRIGHT_DIR, GOAL_DIR

logger = logging.getLogger("forge.stages.copyright")

# §E.2 default whitelist (creative commons + public domain + proprietary licenses)
ALLOWED_LICENSES: Set[str] = {
    "public_domain",
    "cc0",
    "cc-by",
    "cc-by-sa",
    "cc-by-nc",
    "cc-by-nc-sa",
    "cc-by-nd",
    "cc-by-nc-nd",
    "mit",
    "apache-2.0",
    "goal_owned",     # source explicitly declared owned in goal.yaml
    "authored_self",  # the raw directory is self-authored by default
}

# §E.3 watermark strings (any match -> reject) — functional patterns against Chinese
# watermark boilerplate; keep the Chinese text as data
_WATERMARK_PATTERNS = [
    re.compile(r"未经\s*(?:许可|授权|允许)\s*(?:不得)?(?:转载|复制|传播|复制)"),
    re.compile(r"版权所有[，,]? *(?:(?:盗|违)版必究|侵权必究|All Rights Reserved)"),
    re.compile(r"All Rights Reserved"),
    re.compile(r"Copyright\s*©?\s*\d{4}\s+[A-Za-z]"),
    re.compile(r"©\s*\d{4}"),  # bare © + year also counts
    re.compile(r"禁止\s*(?:未经\s*)?(?:授权\s*)?(?:转载|复制|分享)"),
]

SOURCE_MIN_LENGTH = 100  # lingxi 2026-08-20: 200->100, a 4-act short drama is ~180 chars; the old threshold falsely rejected 86% of data


def _watermark_score(text: str) -> int:
    """Return the number of watermark patterns matched"""
    n = 0
    for pat in _WATERMARK_PATTERNS:
        if pat.search(text):
            n += 1
    return n


def _evaluate(doc: Dict[str, Any], allowed_licenses: Set[str]) -> Dict[str, Any]:
    """Three-layer gate for a single doc. Returns {ok, reasons: [...], details: {...}}"""
    reasons = []
    details = {}

    # L1 license
    license_name = (doc.get("source_license") or doc.get("license") or "").lower().strip()
    if not license_name:
        # Default: source_name starting with writer_*/goal -> author_owned
        # (writer_dual_* / writer_mabo_wangxo_* / writer_* all inherit this)
        src = doc.get("source_name") or doc.get("source_type") or ""
        if (src.startswith("writer_") or
            src.startswith("authored") or
            src == "goal_owned"):
            license_name = "authored_self"
        else:
            license_name = "unknown"
    if license_name not in allowed_licenses:
        reasons.append(f"license '{license_name}' not in whitelist")
    details["effective_license"] = license_name
    details["license_ok"] = license_name in allowed_licenses

    # L2 watermark
    content = doc.get("content", "")
    wm = _watermark_score(content)
    if wm > 0:
        reasons.append(f"watermark detected: {wm} matches")
    details["watermark_count"] = wm
    details["watermark_ok"] = wm == 0

    # L3 length
    doc_len = len(content)
    if doc_len < SOURCE_MIN_LENGTH:
        reasons.append(f"doc length {doc_len} < min {SOURCE_MIN_LENGTH}")
    details["doc_length"] = doc_len
    details["length_ok"] = doc_len >= SOURCE_MIN_LENGTH

    return {
        "ok": len(reasons) == 0,
        "reasons": reasons,
        "details": details,
    }


def _load_allowed_licenses(goal_id: str) -> Set[str]:
    """Base whitelist, optionally extended by goal.yaml via copyright.allowed_licenses."""
    allowed = set(ALLOWED_LICENSES)
    try:
        cands = (glob.glob(os.path.join(GOAL_DIR, f"*{goal_id}*.yaml")) +
                 glob.glob(os.path.join(GOAL_DIR, f"*{goal_id}*.yml")))
        for g in cands:
            try:
                import yaml
                with open(g, "r", encoding="utf-8") as gf:
                    cfg = yaml.safe_load(gf) or {}
                extra = (cfg.get("copyright") or {}).get("allowed_licenses")
                if extra:
                    allowed.update(extra)
                    print(f"[copyright] goal overrides allowed_licenses +{extra} from {g}",
                          file=sys.stderr, flush=True)
                    break
            except Exception:
                pass
    except Exception:
        pass
    return allowed


def run(goal_id: str) -> Dict[str, Any]:
    """Stage 4 entry: three-layer copyright gate over audited docs.

    Reads AUDIT_DIR/<goal_id>.jsonl; writes COPYRIGHT_DIR/<goal_id>.jsonl
    for passing docs plus a .rejected.jsonl side file with per-doc reasons.
    """
    try:
        in_path = os.path.join(AUDIT_DIR, f"{goal_id}.jsonl")
        if not os.path.isfile(in_path):
            return stage_result("copyright", ok=False, input_count=0, output_count=0,
                                errors=[{"type": "audit_not_found", "detail": in_path, "recoverable": False}])

        allowed_licenses = _load_allowed_licenses(goal_id)

        docs: List[Dict[str, Any]] = []
        with open(in_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                docs.append(json.loads(line))

        kept: List[Dict[str, Any]] = []
        rejected: List[Dict[str, Any]] = []
        gate_stats = {"license_ok": 0, "watermark_ok": 0, "length_ok": 0}

        for d in docs:
            verdict = _evaluate(d, allowed_licenses)
            for k in gate_stats:
                gate_stats[k] += int(verdict["details"].get(k, 0))
            if verdict["ok"]:
                d["copyright_held"] = True
                d["copyright_details"] = verdict["details"]
                kept.append(d)
            else:
                d["copyright_held"] = False
                d["copyright_rejection_reasons"] = verdict["reasons"]
                d["copyright_details"] = verdict["details"]
                rejected.append(d)

        os.makedirs(COPYRIGHT_DIR, exist_ok=True)
        out_path = os.path.join(COPYRIGHT_DIR, f"{goal_id}.jsonl")
        with open(out_path, "w", encoding="utf-8") as f:
            for d in kept:
                f.write(json.dumps(d, ensure_ascii=False) + "\n")

        rej_path = os.path.join(COPYRIGHT_DIR, f"{goal_id}.rejected.jsonl")
        with open(rej_path, "w", encoding="utf-8") as f:
            for d in rejected:
                f.write(json.dumps(d, ensure_ascii=False) + "\n")

        return stage_result(
            "copyright",
            ok=True,
            input_count=len(docs),
            output_count=len(kept),
            rejected_count=len(rejected),
            gate_stats=gate_stats,
            allowed_licenses=sorted(allowed_licenses),
            cleared_path=out_path,
            rejected_path=rej_path,
        )
    except Exception as e:
        logger.exception("copyright stage crashed")
        return stage_result("copyright", ok=False, input_count=0, output_count=0,
                            errors=[{"type": "stage_crash", "detail": str(e), "recoverable": False}])
