"""stages/audit_stage.py — Stage 3: quality audit (Phase 1: L1 heuristics only)

§D.2 Layer 1 heuristics (Chinese):
  - Chinese_char_ratio ≥ 0.3
  - repetition_rate ≤ 0.30 (3-gram repetition ratio)
  - 10 ≤ avg_sentence_len ≤ 200
  - special_char_ratio ≤ 0.30
  - 50 ≤ doc_len ≤ 5000 chars
  - unique_token_ratio ≥ 0.40
  - not pure list/table/code

Phase 1: no L2 fastText / L3 Ollama yet (Phase 2-3)

§D.3 quality score -> training weight (written to the quality_score field;
senses/data.py expects the ≥0.8/0.5/0.3 bands)
"""

from __future__ import annotations
import os
import sys
import json
import re
import logging
from typing import Dict, Any, List

from ._common import stage_result, DEDUP_DIR, AUDIT_DIR
try:
    from .audit_l2 import apply_l2 as _l2_apply, train_from_docs as _l2_train
    try:
        from .audit_l2 import chinese_specific_score as _cn_score
        CN_HEURISTICS_AVAILABLE = True
    except ImportError:
        CN_HEURISTICS_AVAILABLE = False
        _cn_score = None
    L2_AVAILABLE = True
    # fasttext crashes under numpy >= 2.0 when calling np.array(probs, copy=False)
    # (ValueError: Unable to avoid copy). Monkey-patch the offending source line in
    # fasttext.FastText.predict directly.
    try:
        import numpy as _np_ft
        if int(_np_ft.__version__.split(".")[0]) >= 2:
            import fasttext as _ft
            import fasttext.FastText as _ft_mod
            _ft_file = _ft_mod.__file__
            with open(_ft_file, "r", encoding="utf-8") as _f:
                _src = _f.read()
            if "np.array(probs, copy=False)" in _src and "asarray" not in _src.split("np.array(probs, copy=False)")[0][-60:]:
                _src2 = _src.replace(
                    "return labels, np.array(probs, copy=False)",
                    "return labels, np.asarray(probs)",
                )
                with open(_ft_file, "w", encoding="utf-8") as _f:
                    _f.write(_src2)
                print(f"[audit_stage] PATCHED fasttext.FastText.predict for numpy>=2.0 compat", file=sys.stderr, flush=True)
    except Exception as _e:
        print(f"[audit_stage] fasttext patch probe failed (non-fatal): {_e}", file=sys.stderr, flush=True)
except ImportError:
    L2_AVAILABLE = False
    _l2_apply = None
    _l2_train = None
    CN_HEURISTICS_AVAILABLE = False
    _cn_score = None
try:
    from .audit_l3 import audit_l3 as _l3_audit
    L3_AVAILABLE = True
except ImportError:
    L3_AVAILABLE = False
    _l3_audit = None

logger = logging.getLogger("forge.stages.audit")

# §D.2 thresholds (Phase 1)
THRESHOLDS = {
    # luban P1 fix (b): markdown-friendly + higher Chinese density
    # the old 0.3/0.30 rejected 1239/1683 (74%); sampling showed most were technical md
    # writer training only needs high Chinese literary density
    "min_chinese_char_ratio": 0.40,   # old 0.3 -> 0.4: exclude clearly technical md (chinese < 30%)
    "max_repetition_rate": 0.45,      # old 0.30 -> 0.45: relax false hits from markdown lists/quote symbols
    "min_avg_sentence_len": 10,
    "max_avg_sentence_len": 200,
    "max_special_char_ratio": 0.30,
    "min_doc_chars": 50,
    "max_doc_chars": 5000,
    "min_unique_token_ratio": 0.40,
}

_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_SPECIAL_RE = re.compile(r"[^\w\s\u4e00-\u9fff，。！？、；：\"'（）《》——…·]")
_SENT_SPLIT_RE = re.compile(r"[。！？!?]+|\n+")


def _strip_json_fragments(text: str) -> str:
    """Remove top-level {...} JSON fragments (balanced-brace matching), keep the rest.

    The pubaudit SLM's response is nested JSON; when mixed into the Chinese prompt it
    drags chinese_char_ratio below 0.4 and falsely triggers _quality_score rejection.
    Idea: strip every top-level {...} block as JSON, compute the ratio only on the
    remaining Chinese text.
    Implementation: balanced-brace stack scan; braces inside string literals don't count.
    """
    if not text:
        return text
    out = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch == "{":
            # Try to match a balanced block; on failure, output the char as-is
            depth = 1
            j = i + 1
            in_str = False
            esc = False
            while j < n and depth > 0:
                c = text[j]
                if in_str:
                    if esc:
                        esc = False
                    elif c == "\\":
                        esc = True
                    elif c == '"':
                        in_str = False
                else:
                    if c == '"':
                        in_str = True
                    elif c == "{":
                        depth += 1
                    elif c == "}":
                        depth -= 1
                j += 1
            if depth == 0:
                # Validate: does this look like JSON (allow whitespace + at least one ":" or "true/false/null")
                block = text[i:j]
                stripped = block.strip()
                if stripped.startswith("{") and (":" in stripped):
                    i = j
                    continue
            out.append(ch)
            i += 1
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def _chinese_char_ratio(text: str) -> float:
    """Ratio of CJK characters after stripping top-level JSON fragments."""
    # JSON-aware: pubaudit-style responses are JSON strings; strip them before computing the Chinese ratio
    stripped = _strip_json_fragments(text)
    if not stripped:
        return 0.0
    cjk = len(_CJK_RE.findall(stripped))
    return cjk / max(len(stripped), 1)


def _special_char_ratio(text: str) -> float:
    """Ratio of special/non-word characters (excluding common CJK punctuation)."""
    if not text:
        return 0.0
    return len(_SPECIAL_RE.findall(text)) / max(len(text), 1)


def _repetition_rate(text: str, k: int = 3) -> float:
    """3-gram repetition ratio (character-level)"""
    text = re.sub(r"\s+", "", text)
    if len(text) < k:
        return 0.0
    ngrams = [text[i:i + k] for i in range(len(text) - k + 1)]
    if not ngrams:
        return 0.0
    return 1.0 - len(set(ngrams)) / len(ngrams)


def _avg_sentence_len(text: str) -> float:
    """Average sentence length in chars (split by CJK/Latin sentence enders)."""
    sents = [s.strip() for s in _SENT_SPLIT_RE.split(text) if s.strip()]
    if not sents:
        return 0.0
    return sum(len(s) for s in sents) / len(sents)


def _unique_token_ratio(text: str) -> float:
    """Unique-token ratio (words + individual CJK chars); 0.0 for empty text."""
    tokens = re.findall(r"\w+|[\u4e00-\u9fff]", text)
    if not tokens:
        return 0.0
    return len(set(tokens)) / len(tokens)


def _looks_like_code_or_list(text: str) -> bool:
    """Rough check: many `def`/`class`/`{`/`}` tokens, or most lines starting with `1.`/`-`"""
    code_kw = len(re.findall(r"\b(def|class|import|return|if|else|for|while)\b", text))
    if code_kw > 5:
        return True
    lines = text.splitlines()
    if len(lines) < 5:
        return False
    list_lines = sum(1 for l in lines if re.match(r"^\s*(\d+[.)]|[-*+])\s+", l))
    return list_lines / len(lines) > 0.7


def _quality_score(text: str) -> tuple[float, str | None]:
    """Return (score, rejection_reason). Pass -> (score>=0.3, None); fail -> (0.0, reason)."""
    t = THRESHOLDS
    doc_len = len(text)
    if doc_len < t["min_doc_chars"] or doc_len > t["max_doc_chars"]:
        return 0.0, f"doc_len {doc_len} out of [{t['min_doc_chars']}, {t['max_doc_chars']}]"

    if _chinese_char_ratio(text) < t["min_chinese_char_ratio"]:
        return 0.0, f"chinese_ratio < {t['min_chinese_char_ratio']}"

    rep = _repetition_rate(text)
    if rep > t["max_repetition_rate"]:
        return 0.0, f"repetition_rate {rep:.3f} > {t['max_repetition_rate']}"

    avg_sl = _avg_sentence_len(text)
    if avg_sl and (avg_sl < t["min_avg_sentence_len"] or avg_sl > t["max_avg_sentence_len"]):
        return 0.0, f"avg_sentence_len {avg_sl:.1f} out of range"

    spec = _special_char_ratio(text)
    if spec > t["max_special_char_ratio"]:
        return 0.0, f"special_char_ratio {spec:.3f} > {t['max_special_char_ratio']}"

    utr = _unique_token_ratio(text)
    if utr < t["min_unique_token_ratio"]:
        return 0.0, f"unique_token_ratio {utr:.3f} < {t['min_unique_token_ratio']}"

    if _looks_like_code_or_list(text):
        return 0.0, "looks like code or list"

    # §D.4 Chinese-specific heuristics (optional)
    if CN_HEURISTICS_AVAILABLE and _cn_score:
        cn_s, cn_r = _cn_score(text)
        if cn_s == 0.0 and cn_r is not None:
            return 0.0, cn_r

    # Passed; compute score: weighted blend (clamped to [0.3, 1.0])
    score = 0.3
    # Higher Chinese ratio is better (0.5 base + 0.5 * ratio)
    score += 0.5 * min(_chinese_char_ratio(text), 1.0)
    # Lower repetition is better
    score += 0.2 * (1.0 - min(rep / t["max_repetition_rate"], 1.0))
    # Bonus for sentence length in the middle band
    if 30 <= avg_sl <= 100:
        score += 0.1
    elif 20 <= avg_sl <= 150:
        score += 0.05
    return min(score, 1.0), None


def _quality_band(score: float) -> str:
    """§D.3 three-band classification (expected by senses/data.py)"""
    if score >= 0.8:
        return "high"
    if score >= 0.5:
        return "medium"
    return "low"


def run(goal_id: str) -> Dict[str, Any]:
    """Stage 3 entry: quality audit with L1 heuristics + optional L2/L3.

    Reads DEDUP_DIR/<goal_id>.jsonl, writes AUDIT_DIR/<goal_id>.jsonl
    plus a .rejected.jsonl side file. Attaches quality_score/quality_band
    (and l2_/l3_ markers) per doc.
    """
    try:
        in_path = os.path.join(DEDUP_DIR, f"{goal_id}.jsonl")
        if not os.path.isfile(in_path):
            return stage_result("audit", ok=False, input_count=0, output_count=0,
                                errors=[{"type": "dedup_not_found", "detail": in_path, "recoverable": False}])

        docs: List[Dict[str, Any]] = []
        with open(in_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                docs.append(json.loads(line))

        kept: List[Dict[str, Any]] = []
        rejected: List[Dict[str, Any]] = []
        qdist = {"high": 0, "medium": 0, "low": 0}

        for d in docs:
            text = d.get("content", "")
            score, reason = _quality_score(text)
            if reason is not None:
                d["quality_score"] = 0.0
                d["quality_rejection_reason"] = reason
                d["quality_band"] = "reject"
                rejected.append(d)
            else:
                d["quality_score"] = score
                band = _quality_band(score)
                d["quality_band"] = band
                qdist[band] = qdist.get(band, 0) + 1
                kept.append(d)

        # §D.2 L2 + L3: bootstrapped fastText, Ollama spot check
        l2_result = None
        l3_result = None
        if L2_AVAILABLE and len(kept) >= 30:
            l2_result = _l2_apply(kept) if _l2_apply else None
            logger.info("L2 fasttext: %s",
                        l2_result.get("reason") if l2_result else "skip")
            if l2_result and l2_result.get("ok"):
                w = l2_result.get("weight", 0.4)
                # Reset qdist: recompute all bands after L2 weighting (avoids +-1 accumulation errors)
                new_qdist = {"high": 0, "medium": 0, "low": 0}
                for d in kept:
                    l1 = d.get("quality_score", 0.0)
                    l2 = d.get("l2_score", 0.0)
                    d["quality_score"] = round((1 - w) * l1 + w * l2, 4)
                    new_band = _quality_band(d["quality_score"])
                    d["quality_band"] = new_band
                    new_qdist[new_band] += 1
                qdist.clear()
                qdist.update(new_qdist)

        # §D.2 L3 Ollama spot check: sample 5% of docs (on by default, FORGE_DISABLE_L3=1 to disable)
        if L3_AVAILABLE and len(kept) >= 30 and os.environ.get("FORGE_DISABLE_L3") != "1" and _l3_audit:
            try:
                l3_result = _l3_audit(kept)
                logger.info("L3 Ollama: %s", l3_result)
            except Exception as e:
                logger.warning("L3 audit failed: %s", e)
                l3_result = {"ok": False, "n_audited": 0, "n_rejected_l3": 0, "error": str(e)}
        else:
            l3_result = {"ok": False, "n_audited": 0, "n_rejected_l3": 0, "reason": "disabled_or_too_few_docs"}

        # L3 rejects move docs from kept to rejected
        if l3_result and l3_result.get("n_rejected_l3", 0) > 0:
            new_kept = []
            for d in kept:
                if d.get("l3_keep") is False or d.get("quality_band") == "l3_reject":
                    rejected.append(d)
                else:
                    new_kept.append(d)
            kept = new_kept
            new_qdist = {"high": 0, "medium": 0, "low": 0}
            for d in kept:
                band = d.get("quality_band", "low")
                if band not in new_qdist:
                    band = "low"
                new_qdist[band] += 1
            qdist.clear()
            qdist.update(new_qdist)

        os.makedirs(AUDIT_DIR, exist_ok=True)
        out_path = os.path.join(AUDIT_DIR, f"{goal_id}.jsonl")
        with open(out_path, "w", encoding="utf-8") as f:
            for d in kept:
                f.write(json.dumps(d, ensure_ascii=False) + "\n")

        rej_path = os.path.join(AUDIT_DIR, f"{goal_id}.rejected.jsonl")
        with open(rej_path, "w", encoding="utf-8") as f:
            for d in rejected:
                f.write(json.dumps(d, ensure_ascii=False) + "\n")

        return stage_result(
            "audit",
            ok=True,
            input_count=len(docs),
            output_count=len(kept),
            rejected_count=len(rejected),
            quality_distribution=qdist,
            audited_path=out_path,
            rejected_path=rej_path,
            thresholds=THRESHOLDS,
            l2_fasttext=l2_result,
            l3_ollama=l3_result,
        )
    except Exception as e:
        logger.exception("audit stage crashed")
        return stage_result("audit", ok=False, input_count=0, output_count=0,
                            errors=[{"type": "stage_crash", "detail": str(e), "recoverable": False}])
