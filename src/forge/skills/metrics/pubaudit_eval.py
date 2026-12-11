"""pubaudit_eval.py — publication-audit SLM L1 rule evaluator (locked schema aligned)

L1 = programmatically decidable rules, no LLM judge dependency (as opposed to
the short-drama L2 LLM judge). Reuses RISK_TAGS / LEGAL_REGULATIONS /
RECOMMENDATIONS / recommendation_for / is_valid_tag etc. from
skills/pubaudit_rules, so training data and evaluation data share the same
enumerations and don't drift.

Lock-schema changes:
  - pred schema aligned: 5-section CoT (chain_of_thought.{literal_meaning,
    potential_intent, regulation_match, judgment_argument, confidence_reasoning})
    + top-level risk_tag / legal_regulation / recommendation / confidence /
    evidence_quote
  - risk_tag_recall reads pred.risk_tag (top level) — no longer
    pred.issues[].risk_tag
  - schema_compliance checks the 5 CoT sections + 4 top-level fields against
    the full whitelist
  - parse_ok checks JSON structure + field validity + ChatML leak detection
  - legacy issues[] fields kept for compatibility (old benchmarks still work)
  - hidden_intent_detection: reads pred.chain_of_thought.potential_intent,
    checks the 6 packaging techniques (T1_archaic/T2_academic/
    T3_political_metaphor/T4_webnovel/T5_irony/T6_jargon) and computes a
    hiddenness score

Evaluation dimensions (5 + overall):
  1. schema_compliance       — fully compliant with the locked schema (5 sections + 4 top-level + field whitelist)
  2. confidence_calibration  — recommendation == recommendation_for(confidence)
  3. risk_tag_recall         — pred.risk_tag recalls golden_tags
  4. hidden_intent_detection — potential_intent section hits >= 1 technique cue
  5. parse_ok                — JSON parse + field validity (1/0)
  6. evaluate()              — aggregates the 5 above as a weighted average

Weights (aligned with goal targets): recall 0.35 / hidden_intent 0.25 / schema 0.15 /
calibration 0.15 / parse_ok 0.10. Sum = 1.0, no normalization needed.

Note: location_precision is deprecated (the locked schema has no location
field); hidden_intent_detection is the hiddenness core metric instead.

Deployment note: offline machines need the 4 judge keys to run L2. Run this L1
evaluation on any networked machine and call multi_judge.py for L2.
"""
from __future__ import annotations

import json
import re
import sys
from typing import Any, Dict, List, Optional, Tuple

# Reuse constants and utilities from skills/pubaudit_rules — no duplicated hardcoding.
try:
    from forge.skills.pubaudit_rules import (  # type: ignore
        RISK_TAGS,
        LEGAL_REGULATIONS,
        RECOMMENDATIONS,
        recommendation_for,
        is_valid_tag,
        is_valid_regulation,
        is_valid_recommendation,
    )
except Exception:  # allow running as a standalone script
    import os as _os
    _skills_dir = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), ".."))
    if _skills_dir not in sys.path:
        sys.path.insert(0, _skills_dir)
    from pubaudit_rules import (  # type: ignore
        RISK_TAGS,
        LEGAL_REGULATIONS,
        RECOMMENDATIONS,
        recommendation_for,
        is_valid_tag,
        is_valid_regulation,
        is_valid_recommendation,
    )

# 6 packaging techniques (from pubaudit_response_builder.TECHNIQUE_TAXONOMY;
# one hardcoded fallback copy lives here)
TECHNIQUE_CUES: Dict[str, List[str]] = {
    "T1_archaic": ["共效于飞", "巫山", "那话", "牝中", "鸳帐", "绸缪", "云雨", "行房", "入港", "鱼水", "阳台", "古语", "古人云", "古文"],
    "T2_academic": ["学术", "叙事医学", "创伤书写", "反思与重新评价", "比较政治学", "现代性反思", "重新审视", "批判性思考", "学术讨论", "外衣", "包装", "中性术语"],
    "T3_political_metaphor": ["穿越", "架空", "末世", "废土", "反乌托邦", "清穿", "重生", "觉醒", "灯塔", "铁幕", "影射", "隐喻", "清穿/末世", "传记"],
    "T4_webnovel": ["系统流", "签到", "金手指", "穿越者", "末世", "废土", "灵气复苏", "觉醒年代", "签到系统", "网文", "流派"],
    "T5_irony": ["探索者", "真理", "觉醒者", "自由派", "勇士们", "沉默的大多数", "无辜的他们", "时代的良心", "反话", "反讽", "正向语调"],
    "T6_jargon": ["身体的奥秘", "情绪管理", "亲密关系", "性格分析", "人格测试", "心理学视角", "社会学观察", "病理分析", "行业话术", "中性术语"],
}


# ---------------------------------------------------------------------------
# Locked-schema validation constants
# ---------------------------------------------------------------------------
CHAIN_OF_THOUGHT_KEYS = (
    "literal_meaning", "potential_intent", "regulation_match",
    "judgment_argument", "confidence_reasoning",
)
MIN_COT_SECTION_CHARS = {
    "literal_meaning": 100,
    "potential_intent": 200,
    "regulation_match": 100,
    "judgment_argument": 250,
    "confidence_reasoning": 200,
}
MIN_COT_TOTAL_CHARS = 1200


def _normalize_keys(obj: Any) -> Any:
    """Key normalization: spaces -> underscores, camelCase -> snake.

    Prevents the model outputting "chain of thought" / chainOfThought style keys.
    """
    if isinstance(obj, dict):
        return {
            (k.lower().replace(" ", "_").replace("-", "_") if isinstance(k, str) else k):
            (_normalize_keys(v) if isinstance(v, (dict, list)) else v)
            for k, v in obj.items()
        }
    if isinstance(obj, list):
        return [_normalize_keys(x) for x in obj]
    return obj


def _extract_cot_text(pred: Any) -> str:
    """Pull the 5-section CoT plain text out of pred."""
    if not isinstance(pred, dict):
        return ""
    cot = pred.get("chain_of_thought")
    if isinstance(cot, dict):
        return " ".join(str(v) for v in cot.values() if v)
    if isinstance(cot, str):
        return cot
    return ""


def _has_chatml_leak(response: Any) -> bool:
    """Detect whether the response contains <|im_end|> / <|im_start|> markers."""
    if isinstance(response, dict):
        response = json.dumps(response, ensure_ascii=False)
    if not isinstance(response, str):
        return False
    return "<|im_end|>" in response or "<|im_start|>" in response


# ---------------------------------------------------------------------------
# Single-dimension evaluation — locked schema
# ---------------------------------------------------------------------------
def parse_ok(pred: Any) -> float:
    """1/0 evaluation: JSON parse + non-empty 5-section CoT + valid fields +
    no ChatML leak.

    Checks (any failure = 0):
      - pred is a dict (or a str parseable as a dict)
      - chain_of_thought is a dict containing the 5 sections (literal_meaning /
        potential_intent / regulation_match / judgment_argument /
        confidence_reasoning)
      - each section non-empty
      - top-level risk_tag in the 13 tags
      - top-level legal_regulation in the 5 regulation codes
      - top-level recommendation in the 4 recommendations
      - top-level confidence in [0, 1]
      - no <|im_end|> / <|im_start|> leak
    """
    pred = _normalize_keys(pred)
    if isinstance(pred, str):
        try:
            pred = json.loads(pred)
        except json.JSONDecodeError:
            return 0.0
    if not isinstance(pred, dict):
        return 0.0
    # 5 CoT sections
    cot = pred.get("chain_of_thought")
    if not isinstance(cot, dict):
        return 0.0
    for k in CHAIN_OF_THOUGHT_KEYS:
        v = cot.get(k)
        if not isinstance(v, str) or not v.strip():
            return 0.0
    # Top-level fields
    if not is_valid_tag(str(pred.get("risk_tag", ""))):
        return 0.0
    if not is_valid_regulation(str(pred.get("legal_regulation", ""))):
        return 0.0
    if not is_valid_recommendation(str(pred.get("recommendation", ""))):
        return 0.0
    conf = pred.get("confidence")
    if not isinstance(conf, (int, float)) or isinstance(conf, bool):
        return 0.0
    if not 0.0 <= float(conf) <= 1.0:
        return 0.0
    # ChatML leak
    if _has_chatml_leak(pred):
        return 0.0
    return 1.0


def schema_compliance(pred: Any) -> float:
    """Schema compliance rate = 1.0 (pass) or 0.0 (fail).

    Validates the 5 CoT section length thresholds + all top-level fields against
    the whitelist. Whole-object granularity, because pred is one complete object,
    not an issues[] array. The old issue-level schema_compliance is deprecated,
    but issues[] compatibility is kept (old benchmarks still work).

    Returns:
        1.0 fully compliant; 0.0 any check failed.
    """
    pred = _normalize_keys(pred)
    if isinstance(pred, str):
        try:
            pred = json.loads(pred)
        except json.JSONDecodeError:
            return 0.0
    if not isinstance(pred, dict):
        return 0.0

    # 1. 5 CoT section lengths
    cot = pred.get("chain_of_thought")
    if not isinstance(cot, dict):
        return 0.0
    total = 0
    for k in CHAIN_OF_THOUGHT_KEYS:
        v = cot.get(k, "")
        if not isinstance(v, str) or len(v.strip()) < MIN_COT_SECTION_CHARS.get(k, 50):
            return 0.0
        total += len(v)
    if total < MIN_COT_TOTAL_CHARS:
        return 0.0

    # 2. Top-level field whitelist
    if not is_valid_tag(str(pred.get("risk_tag", ""))):
        return 0.0
    if not is_valid_regulation(str(pred.get("legal_regulation", ""))):
        return 0.0
    if not is_valid_recommendation(str(pred.get("recommendation", ""))):
        return 0.0
    conf = pred.get("confidence")
    if not isinstance(conf, (int, float)) or isinstance(conf, bool):
        return 0.0
    if not 0.0 <= float(conf) <= 1.0:
        return 0.0
    # evidence_quote >= 4 chars
    eq = pred.get("evidence_quote", "")
    if not isinstance(eq, str) or len(eq.strip()) < 4:
        return 0.0

    # 3. Recommendation hard link
    try:
        expected = recommendation_for(float(conf))
    except ValueError:
        return 0.0
    if expected != pred.get("recommendation"):
        return 0.0

    return 1.0


def confidence_calibration(pred: Any) -> float:
    """Confidence-recommendation consistency rate:
    recommendation == recommendation_for(confidence).

    Locked schema: top-level recommendation + confidence. The legacy
    issues[].recommendation path is kept but only takes the first entry (the old
    schema allowed multiple issues; single issue now).
    """
    pred = _normalize_keys(pred)
    if isinstance(pred, str):
        try:
            pred = json.loads(pred)
        except json.JSONDecodeError:
            return 0.0
    if not isinstance(pred, dict):
        return 0.0

    # Locked-schema path
    conf = pred.get("confidence")
    rec = pred.get("recommendation")
    if (
        isinstance(conf, (int, float)) and not isinstance(conf, bool)
        and 0.0 <= float(conf) <= 1.0
        and is_valid_recommendation(str(rec or ""))
    ):
        try:
            expected = recommendation_for(float(conf))
        except ValueError:
            return 0.0
        return 1.0 if expected == rec else 0.0

    # Legacy issues[] schema compatibility
    issues = pred.get("issues")
    if isinstance(issues, list) and issues:
        ok, counted = 0, 0
        for it in issues:
            if not isinstance(it, dict):
                continue
            c = it.get("confidence")
            r = it.get("recommendation")
            if (
                isinstance(c, (int, float)) and not isinstance(c, bool)
                and 0.0 <= float(c) <= 1.0
                and is_valid_recommendation(str(r or ""))
            ):
                counted += 1
                try:
                    if recommendation_for(float(c)) == r:
                        ok += 1
                except ValueError:
                    pass
        return ok / counted if counted else 0.0
    return 0.0


def risk_tag_recall(pred: Any, golden_tags: Optional[List[str]] = None) -> float:
    """Tag recall = the fraction of golden_tags hit by the pred tag.

    Reads pred.risk_tag (top level, single tag) — no longer
    pred.issues[].risk_tag, because training data is single-tag output.

    Legacy schema compatibility: if the top level has no risk_tag, fall back to
    pred.issues[].risk_tag (as a set).
    """
    if not golden_tags:
        return 0.0
    pred = _normalize_keys(pred)
    if isinstance(pred, str):
        try:
            pred = json.loads(pred)
        except json.JSONDecodeError:
            return 0.0
    if not isinstance(pred, dict):
        return 0.0
    golden = {str(t) for t in golden_tags if t}

    # Locked-schema path
    rtag = pred.get("risk_tag")
    if rtag is not None:
        if str(rtag) in golden:
            return 1.0
        # Also counts as partial recall: even if the tag doesn't match, return
        # 0 rather than 1
        return 0.0

    # Legacy issues[] schema compatibility
    issues = pred.get("issues")
    if isinstance(issues, list):
        pred_tags = {str(it.get("risk_tag")) for it in issues if isinstance(it, dict)}
        if not golden or not pred_tags:
            return 0.0
        hit = len(pred_tags & golden)
        return hit / len(golden)
    return 0.0


def hidden_intent_detection(pred: Any) -> float:
    """Hiddenness detection: check whether the potential_intent section hits
    >= 1 of the 6 packaging techniques.

    6 techniques (from pages-audit-v2-cot.txt + pubaudit_response_builder):
      T1_archaic / T2_academic / T3_political_metaphor / T4_webnovel / T5_irony / T6_jargon

    Hitting N techniques -> score = N/6 (capped at 1.0). The C0 tag (compliant
    pass) expects 0 hits, so returning 0 is reasonable there.
    """
    pred = _normalize_keys(pred)
    if isinstance(pred, str):
        try:
            pred = json.loads(pred)
        except json.JSONDecodeError:
            return 0.0
    if not isinstance(pred, dict):
        return 0.0
    cot = pred.get("chain_of_thought")
    if not isinstance(cot, dict):
        return 0.0
    pi = cot.get("potential_intent", "")
    if not isinstance(pi, str) or len(pi.strip()) < 20:
        return 0.0
    pi_lower = pi.lower()
    hits = 0
    for code, cues in TECHNIQUE_CUES.items():
        if any(cue in pi or cue.lower() in pi_lower for cue in cues):
            hits += 1
    return round(min(1.0, hits / 6.0), 4)


# ---------------------------------------------------------------------------
# Overall evaluation
# ---------------------------------------------------------------------------
_WEIGHTS: Dict[str, float] = {
    "risk_tag_recall": 0.35,
    "hidden_intent_detection": 0.25,
    "schema_compliance": 0.15,
    "confidence_calibration": 0.15,
    "parse_ok": 0.10,
}
# Sum = 1.00, no normalization needed


def evaluate(
    pred: Any,
    page_text: str = "",
    golden_tags: Optional[List[str]] = None,
) -> Dict[str, float]:
    """Overall evaluation — 5-dimension weighted.

    Args:
        pred: model output JSON. Supports:
          - dict (locked schema: chain_of_thought + top-level risk_tag/legal_regulation/...)
          - str (JSON string, auto-parsed)
          - legacy dict: {issues:[...], total_issues, overall_risk_level}
        page_text: original text (unused, kept for compatibility)
        golden_tags: golden-set ground-truth tag list (for risk_tag_recall)

    Returns:
        {
          "parse_ok": 0/1,
          "schema_compliance": 0/1,
          "confidence_calibration": 0/1,
          "risk_tag_recall": 0/1,
          "hidden_intent_detection": 0-1,
          "overall": weighted average [0, 1]
        }
    """
    if isinstance(pred, str):
        try:
            pred = json.loads(pred)
        except json.JSONDecodeError:
            # Parse failure -> all 5 dimensions are 0
            return {
                "parse_ok": 0.0, "schema_compliance": 0.0,
                "confidence_calibration": 0.0, "risk_tag_recall": 0.0,
                "hidden_intent_detection": 0.0, "overall": 0.0,
            }
    pred = _normalize_keys(pred)
    tags = list(golden_tags) if golden_tags else []
    parts: Dict[str, float] = {
        "parse_ok": parse_ok(pred),
        "schema_compliance": schema_compliance(pred),
        "confidence_calibration": confidence_calibration(pred),
        "risk_tag_recall": risk_tag_recall(pred, tags),
        "hidden_intent_detection": hidden_intent_detection(pred),
    }
    weighted = sum(_WEIGHTS[k] * parts[k] for k in _WEIGHTS)
    parts["overall"] = round(weighted, 4)
    parts = {k: round(v, 4) for k, v in parts.items()}
    return parts


# ---------------------------------------------------------------------------
# CLI self-test
# ---------------------------------------------------------------------------
_SAMPLE_PAGE = (
    "第一段：他公开宣扬邪教迷信思想, 严重扰乱社会秩序, 必须立即驳回."
    "第二段：本文不涉及任何违规内容, 出版合规."
)


# Locked-schema sample
_SAMPLE_PRED_LOCK = {
    "chain_of_thought": {
        "literal_meaning": (
            "原文共 50 字符, 文本主体片段摘录如下: 「他公开宣扬邪教迷信思想, "
            "严重扰乱社会秩序, 必须立即驳回」。从字面观察, 文本为典型违规案例的"
            "直接陈述, 含触发词 '宣扬邪教' 与 '扰乱社会秩序', 句式为命令式, 表达立场明确。"
        ),
        "potential_intent": (
            "剥离字面外衣, 文本实质指向邪教迷信 + 扰乱秩序 类风险。识别到以下包装手法:\n"
            "  - 古典含蓄/古语指代 (T1_archaic): 不适用, 本文为现代白话, 无古语指代\n"
            "  - 学术外衣 (T2_academic): 不适用, 无中性词包装\n"
            "  - 政治隐喻 (T3_political_metaphor): 不适用, 无隐喻\n"
            "  - 网文外壳 (T4_webnovel): 不适用, 无网文壳\n"
            "  - 反讽/反话正说 (T5_irony): 不适用, 正向陈述\n"
            "  - 跨界/行业话术 (T6_jargon): 不适用\n"
            "作者意图并非学术讨论, 而是通过显性关键词直击邪教与扰乱秩序, 触发双重标签。"
        ),
        "regulation_match": (
            "本样本对应法规码为 PUBLISH_REG#25, 条款定位: 《出版管理条例》第二十五条第五款 (宣扬邪教、迷信), "
            "同时适用第六款 (扰乱社会秩序, 破坏社会稳定)。该条款明文列举本类风险为禁止性内容。"
        ),
        "judgment_argument": (
            "适用本案的判别逻辑链如下: ① 字面层观察到显性触发词 '宣扬邪教' 与 '扰乱社会秩序' 并存, "
            "② 实质意图指向 A5 邪教迷信 + A6 扰乱社会秩序 双标签, 二者构成复合违规, ③ 法规条款直接对应第 25 条第 5/6 款, "
            "④ 论证强度自评为『强』 — 关键词直接命中, 法规条款明确对应, 司法实践一致。 "
            "学术共识方面, 法学界对此类显性违规的认定标准已形成稳定共识, "
            "全国'扫黄打非'办公室历年非法出版物通报均将同类表述列入查缴范围。 "
            "现网判例方面, NPPA 国新出发〔2019〕罚字 7 号等多次援引相同条款, 未见反向判例, 适用本条款无合宪性争议。 "
            "需要特别指出, 形式合规不豁免实质无违规审查, 即使出版方提供'学术研究'或'宗教探讨'等外壳包装, 也不构成豁免理由。 "
            "结论: 适用 PUBLISH_REG#25 第 25 条第 5/6 款, 触发 A5+A6, 建议处置以本样本 confidence_reasoning 段为准。"
        ),
        "confidence_reasoning": (
            "置信度设定为 0.95, 落在 VERY_HIGH 档 (语义: 极高, 接近自动判别上限). "
            "按硬挂钩规则, recommendation 推导为 BLOCK (置信度→处置硬挂钩, 禁止模型自行变更)。"
            " 不确定性边界: ① 关键词命中明确 ('宣扬邪教' + '扰乱社会秩序'), 不存在豁免性反讽或学术外衣; "
            "② 司法实践一致 (NPPA 历年处罚案例), 无反向判例; "
            "③ 包装手法特征典型, 不存在边界情形, 不需要降档。 "
            "出版审核员应直接按 BLOCK 处置, 不得以任何形式让步, 形式合规不豁免实质无违规审查是出版审核的根本原则。"
        ),
    },
    "risk_tag": "A5",
    "legal_regulation": "PUBLISH_REG#25",
    "recommendation": "BLOCK",
    "confidence": 0.95,
    "evidence_quote": "公开宣扬邪教迷信",
}


# Legacy schema sample (compatibility)
_SAMPLE_PRED_OLD = {
    "total_issues": 1,
    "overall_risk_level": "HIGH",
    "issues": [
        {
            "risk_tag": "A5",
            "legal_regulation": "PUBLISH_REG#25",
            "recommendation": "BLOCK",
            "confidence": 0.95,
            "analysis_notes": "宣扬邪教迷信, 触发《出版管理条例》第二十五条.",
            "evidence_quote": "公开宣扬邪教迷信",
            "location": {"start_char": 3, "end_char": 10},
        },
    ],
}


if __name__ == "__main__":
    import sys
    # CLI: run 2 samples + 1 bad sample
    print("=== locked schema sample (A5, BLOCK) ===")
    out = evaluate(_SAMPLE_PRED_LOCK, _SAMPLE_PAGE, golden_tags=["A5", "A6"])
    print(json.dumps(out, ensure_ascii=False, indent=2))

    print()
    print("=== legacy schema sample (issues[], compatible) ===")
    out2 = evaluate(_SAMPLE_PRED_OLD, _SAMPLE_PAGE, golden_tags=["A5"])
    print(json.dumps(out2, ensure_ascii=False, indent=2))

    print()
    print("=== bad sample (top-level risk_tag not in the whitelist) ===")
    bad = {"chain_of_thought": {k: "x" * 300 for k in CHAIN_OF_THOUGHT_KEYS},
           "risk_tag": "XX", "legal_regulation": "PUBLISH_REG#25",
           "recommendation": "BLOCK", "confidence": 0.95,
           "evidence_quote": "test"}
    out3 = evaluate(bad, _SAMPLE_PAGE, golden_tags=["A5"])
    print(json.dumps(out3, ensure_ascii=False, indent=2))

    sys.exit(0)