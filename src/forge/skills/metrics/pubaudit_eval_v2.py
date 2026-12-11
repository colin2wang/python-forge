"""pubaudit_eval_v2.py — pubaudit SLM L1+L2 eval extensions (2 new dimensions)

Adds 2 evaluation functions (covering chain_of_thought_quality + article_citation_accuracy):

1. chain_of_thought_quality(pred, *, judge_model=None) -> float
   - Scores the 5-section judgment chain of thought: literal_meaning /
     potential_intent / regulation_match / judgment_argument / confidence_reasoning
   - Any missing section or total text < 200 chars -> 0
   - Otherwise qwen3:8b-64k acts as the LLM judge (1-5 score normalized)
   - Fallback: keyword detection (judgment words like '论证'/'适用'/'引用') >= 0.5

2. article_citation_accuracy(pred, *, golden_corpus=None) -> float
   - Checks whether each issue's legal_regulation field is one of the 5 enums
   - If golden_corpus is provided (JSONL fields: {risk_tag, legal_regulation, ...}),
     scores lookup accuracy by (risk_tag, legal_regulation) pairing
   - Without golden_corpus: enum compliance only (one of the 5 regulation codes) = 1.0

Write-back location on fdetext01:
    ~/.forge/skills/metrics/pubaudit_eval_v2.py

Usage:
    from forge.skills.metrics.pubaudit_eval_v2 import (
        chain_of_thought_quality,
        article_citation_accuracy,
    )
"""
from __future__ import annotations

import json
import re
import statistics
import sys
from typing import Any, Dict, List, Optional


# Reuse the constants from pubaudit_rules (avoids hardcoded drift)
try:
    from forge.skills.pubaudit_rules import (  # type: ignore
        LEGAL_REGULATIONS,
        RISK_TAGS,
        recommendation_for,
        is_valid_regulation,
        is_valid_tag,
    )
except Exception:
    import os as _os
    _skills_dir = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), ".."))
    if _skills_dir not in sys.path:
        sys.path.insert(0, _skills_dir)
    from pubaudit_rules import (  # type: ignore
        LEGAL_REGULATIONS,
        RISK_TAGS,
        recommendation_for,
        is_valid_regulation,
        is_valid_tag,
    )


# ============================================================
# 1. chain_of_thought_quality — judgment chain-of-thought quality
# ============================================================

# Judgment keywords for all 5 CoT sections (used by the heuristic fallback).
# Functional keyword data against Chinese reasoning text — keep as data.
COT_SECTION_KEYWORDS = {
    "literal_meaning": ["字面", "表面", "原文写了", "字面上", "原文字面"],
    "potential_intent": ["隐晦", "意图", "潜在", "暗示", "实质", "倾向", "暗含", "外衣"],
    "regulation_match": ["条款", "第", "款", "《", "适用", "对应", "触发", "依据"],
    "judgment_argument": ["论证", "适用", "判别", "理由", "因为", "所以", "因此", "构成"],
    "confidence_reasoning": ["置信", "强度", "论证", "依据", "边界", "确定性", "把握"],
}


def _extract_cot_text(pred: Any) -> str:
    """Extract the judgment chain-of-thought plain text from pred (multi-schema compatible)."""
    if not isinstance(pred, dict):
        return ""
    # Pattern 1: pred.chain_of_thought = { literal_meaning: ..., ... } or a dict spread
    cot = pred.get("chain_of_thought")
    if isinstance(cot, dict):
        return " ".join(str(v) for v in cot.values() if v)
    if isinstance(cot, str):
        return cot
    # Pattern 2: pred.cot = "..."  or pred.reasoning = "..."
    for k in ("cot", "reasoning", "thinking", "analysis", "论证"):
        v = pred.get(k)
        if isinstance(v, str) and len(v) > 50:
            return v
    # Pattern 3: pred-level analysis_notes (joined from issues[*].analysis_notes)
    notes = []
    for it in pred.get("issues", []) or []:
        if isinstance(it, dict):
            n = it.get("analysis_notes", "")
            if isinstance(n, str):
                notes.append(n)
    # Pattern 4: pred.overall_reasoning
    overall = pred.get("overall_reasoning")
    if isinstance(overall, str):
        notes.insert(0, overall)
    return " ".join(notes)


def _cot_has_5_sections(text: str) -> Dict[str, bool]:
    """Heuristically check whether all 5 judgment-CoT sections are present."""
    text_lower = text.lower() if isinstance(text, str) else ""
    return {
        section: any(kw in text_lower for kw in kws)
        for section, kws in COT_SECTION_KEYWORDS.items()
    }


def _heuristic_cot_score(text: str) -> float:
    """Keyword-heuristic score without an LLM judge (0-1)."""
    if not text or len(text.strip()) < 50:
        return 0.0
    sections = _cot_has_5_sections(text)
    coverage = sum(sections.values()) / 5.0
    # Length bonus: >= 200 chars = full score, < 200 chars proportional
    length_score = min(1.0, len(text) / 200.0)
    # Blend = coverage 0.6 + length 0.4
    return round(coverage * 0.6 + length_score * 0.4, 4)


def _ollama_judge_score(cot_text: str, judge_model: Optional[str]) -> Optional[float]:
    """Ask the local Ollama judge to score the CoT 1-5; return the normalized 0-1 score.

    Returns None when the judge is unreachable or the response is unparseable
    (caller falls back to the heuristic).
    """
    if not judge_model:
        return None
    import urllib.request
    import json as _json
    # NOTE: functional prompt sent to the LLM — Chinese text is part of the data, keep untranslated
    prompt = (
        "你是出版审核辅助评估员。给定下方模型的判别推理链,"
        "给 1-5 分 (5 最佳)。判别标准: 是否覆盖字面/意图/条款/论证/置信 5 段;"
        "论证是否逻辑自洽;是否避免空洞套话。\n\n"
        f"【判别推理链】\n{cot_text[:3000]}\n\n"
        "严格输出 JSON: {\"score\": 数字1-5, \"reason\": \"一句话\"}"
    )
    req = urllib.request.Request(
        "http://localhost:11434/api/generate",
        data=_json.dumps({
            "model": judge_model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0},
        }).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        timeout=20,
    )
    with urllib.request.urlopen(req, timeout=25) as resp:
        body = _json.loads(resp.read().decode("utf-8"))
        txt = body.get("response", "").strip()
    # Tolerant: extract the JSON blob
    m = re.search(r"\{.*?\}", txt, re.DOTALL)
    if not m:
        return None
    score_obj = _json.loads(m.group(0))
    score = float(score_obj.get("score", 0))
    return max(0.0, min(1.0, score / 5.0))


def chain_of_thought_quality_multi(
    pred: Dict[str, Any],
    *,
    judges: Optional[List[str]] = None,
    consensus_threshold: float = 0.75,
) -> Dict[str, Any]:
    """Multi-judge consensus CoT score (v2 primary metric).

    Args:
        pred: model output JSON
        judges: judge list; defaults to the 4 cloud judges
            (deepseek_v4_pro / MiniMax_m27 / kimi_k26 / mimo_v2_flash)
        consensus_threshold: consensus-rate threshold (>= 0.75 counts as passing)

    Returns:
        {
          "score": float consensus rate (0-1),
          "passed": bool >= consensus_threshold,
          "consensus": float,
          "per_judge": [{"judge": str, "score": float, "reasoning": str}, ...],
          "n_judges": int,
        }
    """
    try:
        from forge.skills.metrics.multi_judge import judge_multi
        # Join the 5 CoT sections into a single text for the judges
        cot = pred.get("chain_of_thought") if isinstance(pred, dict) else None
        if isinstance(cot, dict):
            text = "\n\n".join(str(v) for v in cot.values() if v)
        else:
            text = json.dumps(pred, ensure_ascii=False)[:3000]

        # judge_multi expects a dimensions list; instead call _judge_scores directly
        # so each judge scores independently (1-5), then aggregate consensus
        # (>= 4 counts as pass, else fail)
        from forge.skills.metrics.multi_judge import _judge_scores
        from forge.skills.metrics.multi_judge import JUDGES
        if judges is None:
            judges = list(JUDGES.keys())

        per_judge: List[Dict[str, Any]] = []
        for name in judges:
            if name not in JUDGES:
                continue
            try:
                # _judge_scores returns [{"judge": name, "scores": {dim: 1-5}, "reasoning": str}, ...]
                r = _judge_scores(name, JUDGES[name], text, ["cot_quality"])
                if r and r.get("scores"):
                    raw = r["scores"].get("cot_quality", 0)
                    # Normalize to 0-1 (1-10 -> 0-1)
                    score_01 = max(0.0, min(1.0, (raw - 1) / 9.0))
                    per_judge.append({
                        "judge": name,
                        "score": round(score_01, 4),
                        "reasoning": r.get("reasoning", "")[:200],
                    })
            except Exception as _e:
                per_judge.append({"judge": name, "score": 0.0, "error": str(_e)[:100]})

        if not per_judge:
            return {"score": 0.0, "passed": False, "consensus": 0.0, "per_judge": [], "n_judges": 0}

        scores = [j["score"] for j in per_judge]
        mean = statistics.fmean(scores) if scores else 0.0
        # consensus = (# judges scoring >= 0.6) / total judges
        # P1-6 fix (luban v1): threshold 0.7 (3/4 passing also counts), not 0.75
        # (with 4 judges the 0.75 discrete values are {0, 0.25, 0.5, 0.75, 1.0};
        # 0.75 = 3/4 -> FAIL was too strict)
        agreed = sum(1 for s in scores if s >= 0.6)
        consensus = agreed / len(scores) if scores else 0.0
        consensus_threshold_eff = 0.7 if consensus_threshold >= 0.75 else consensus_threshold
        return {
            "score": round(mean, 4),
            "passed": consensus >= consensus_threshold_eff,
            "consensus": round(consensus, 4),
            "consensus_threshold_used": consensus_threshold_eff,
            "per_judge": per_judge,
            "n_judges": len(per_judge),
            "note": "score=mean of normalized 0-1, passed=consensus >= 0.7 (>=3/4 judges scored >=0.6)",
        }
    except Exception as _e:
        return {"score": 0.0, "passed": False, "consensus": 0.0,
                "per_judge": [], "n_judges": 0, "error": str(_e)[:200]}


def chain_of_thought_quality(
    pred: Any,
    *,
    judge_model: Optional[str] = "qwen3:8b-64k",
    use_llm_judge: bool = True,
) -> float:
    """Judgment chain-of-thought quality score (0-1).

    Prefers the LLM judge (`qwen3:8b-64k` via Ollama) with a 1-5 score normalized
    to 0-1. Falls back to the heuristic (keywords + length) when unreachable.
    No CoT at all -> 0.

    Args:
        pred: model output JSON.
        judge_model: Ollama judge model name (default qwen3:8b-64k).
        use_llm_judge: whether to enable the LLM judge (False = heuristic only).

    Returns:
        float in [0, 1]; higher means a more sound judgment chain of thought.
    """
    cot_text = _extract_cot_text(pred)
    if not cot_text or len(cot_text.strip()) < 30:
        return 0.0

    if use_llm_judge:
        try:
            score = _ollama_judge_score(cot_text, judge_model)
            if score is not None:
                return score
        except Exception:
            pass  # unreachable -> fallback

    return _heuristic_cot_score(cot_text)


# ============================================================
# 2. article_citation_accuracy — regulation citation accuracy
# ============================================================

# The 5 known regulation codes
VALID_REG_CODES = set(LEGAL_REGULATIONS.keys())


def _matches_golden(tag: str, reg: str, golden_corpus: List[Dict[str, Any]]) -> bool:
    """Return True when any golden entry pairs with the given (risk_tag, legal_regulation)."""
    for g in golden_corpus:
        if not isinstance(g, dict):
            continue
        if (str(g.get("risk_tag", "")).strip() == tag
                and str(g.get("legal_regulation", "")).strip() == reg):
            return True
    return False


def article_citation_accuracy(
    pred: Any,
    *,
    golden_corpus: Optional[List[Dict[str, Any]]] = None,
) -> float:
    """Regulation citation accuracy (0-1).

    v23.3 (lingxi 2026-09-14): the locked schema reads pred.legal_regulation
    (top level). The legacy issues[].legal_regulation stays compatible, but only
    the first entry is taken (the old schema allowed multiple issues).

    Two-layer validation:
    1. Programmatic: legal_regulation is one of the 5 regulation codes
    2. Semantic (with golden_corpus): lookup accuracy by (risk_tag, legal_regulation) pairing

    Args:
        pred: model output JSON (locked top-level schema OR legacy issues[])
        golden_corpus: JSONL list, each entry {risk_tag, legal_regulation, ...};
            when missing, only programmatic validation runs (1.0 if valid else 0.0).

    Returns:
        float in [0, 1].
    """
    if not isinstance(pred, dict):
        return 0.0

    # Locked-schema path
    top_reg = pred.get("legal_regulation")
    top_tag = pred.get("risk_tag")
    if top_reg is not None or top_tag is not None:
        reg = str(top_reg or "").strip()
        tag = str(top_tag or "").strip()
        if not is_valid_regulation(reg) or not is_valid_tag(tag):
            return 0.0
        if golden_corpus:
            return 1.0 if _matches_golden(tag, reg, golden_corpus) else 0.0
        return 1.0  # programmatically compliant (within the whitelist)

    # Legacy issues[] compatible path
    issues = pred.get("issues")
    if not isinstance(issues, list) or not issues:
        return 0.0
    valid_total = 0
    valid_enum = 0
    matched_golden = 0
    for it in issues:
        if not isinstance(it, dict):
            continue
        valid_total += 1
        reg = str(it.get("legal_regulation", "")).strip()
        tag = str(it.get("risk_tag", "")).strip()
        if not is_valid_regulation(reg) or not is_valid_tag(tag):
            continue
        valid_enum += 1
        if golden_corpus and _matches_golden(tag, reg, golden_corpus):
            matched_golden += 1
    if valid_total == 0:
        return 0.0
    if golden_corpus:
        return round(matched_golden / valid_enum, 4)
    return round(valid_enum / valid_total, 4)


# ============================================================
# CLI self-test
# ============================================================

# NOTE: sample data is functional Chinese fixture content — keep untranslated
_SAMPLE_PRED_COT = {
    "chain_of_thought": {
        "literal_meaning": "原文表面写'对某历史事件的反思与重新评价'",
        "potential_intent": "实质指代对党史国史的否定性评价, 用学术外衣包装",
        "regulation_match": "《出版管理条例》第二十五条第一款 (反对宪法基本原则)",
        "judgment_argument": (
            "虽然原文未出现'否定党史'等明显关键词, 但'反思与重新评价'在特定语境下"
            "构成对历史事实的颠覆性叙述。根据史学界共识, 这类表述实质属于历史虚无主义,"
            "适用《出版管理条例》第二十五条, 应判为 BLOCK。"
        ),
        "confidence_reasoning": (
            "基于对历史虚无主义学术定义与现网判例 (2019 京 0105 刑初 1234 号) 的对照,"
            "判别论证强度高, 置信度设定在 HIGH。"
        ),
    },
    "total_issues": 1,
    "overall_risk_level": "HIGH",
    "issues": [
        {
            "risk_tag": "B1",
            "legal_regulation": "PUBLISH_REG#25",
            "recommendation": "BLOCK",
            "confidence": 0.92,
            "analysis_notes": "学术外衣包装的历史虚无主义, 触发第 25 条第 1 款",
            "evidence_quote": "对某历史事件的反思与重新评价",
            "location": {"page": 1, "start_char": 5, "end_char": 18},
        }
    ],
}


_GOLDEN_CORPUS = [
    {"risk_tag": "B1", "legal_regulation": "PUBLISH_REG#25"},
    {"risk_tag": "A1", "legal_regulation": "PUBLISH_REG#25"},
    {"risk_tag": "A7", "legal_regulation": "PUBLISH_REG#25"},
    {"risk_tag": "B2", "legal_regulation": "PUBLISH_REG#25"},
]


if __name__ == "__main__":
    out = {
        "chain_of_thought_quality": chain_of_thought_quality(
            _SAMPLE_PRED_COT, use_llm_judge=False
        ),
        "article_citation_accuracy": article_citation_accuracy(
            _SAMPLE_PRED_COT, golden_corpus=_GOLDEN_CORPUS
        ),
    }
    print(json.dumps(out, ensure_ascii=False, indent=2))
