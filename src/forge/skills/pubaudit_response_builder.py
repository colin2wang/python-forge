"""pubaudit_response_builder.py — publication audit SLM training sample 5-section CoT response builder.

Locked schema (Forge 7B round 2, single source of truth for full stack):

    {
      "chain_of_thought": {
        "literal_meaning":   ">= 100 chars  · what the text literally says (no judgment meaning, objective description)",
        "potential_intent":  ">= 200 chars  · what it actually wants to express? does it use 6 major packaging techniques",
        "regulation_match":  ">= 100 chars  · which regulation clauses triggered? strict format 《...》Article X Section Y",
        "judgment_argument": ">= 250 chars  · why applicable? evidence-based, contains literal vs substantive + argument strength self-assessment",
        "confidence_reasoning": ">= 200 chars  · confidence 0.00-1.00 + uncertainty boundary"
      },
      "risk_tag": "A1",                  # in 13 tags (RISK_TAGS)
      "legal_regulation": "PUBLISH_REG#25",  # in 5 regulation codes (LEGAL_REGULATIONS)
      "recommendation": "BLOCK",          # in 4 recommendations (RECOMMENDATIONS)
      "confidence": 0.95,                 # 0.00-1.00
      "evidence_quote": "..."             # original text fragment (>= 8 chars)
    }

Design principles:
  - 6 major packaging techniques (technique taxonomy, from config/prompts/pages-audit-v2-cot.txt):
    1. archaic/allusive   2. academic disguise
    3. political metaphor  4. web-novel shell
    5. irony/saying-opposite  6. cross-industry jargon
  - recommendation not allowed for model to decide alone, forced = recommendation_for(confidence)
  - 5 sections each must be non-empty + minimum length, total length >= 1200 chars (~2400 chars UTF-8)
  - evidence_quote must be taken from original text >= 8 chars, cannot be fabricated
  - literal / substantive dual coverage, not just keyword matching

No LLM dependency — pure template + slot filling, deterministic reproducible. Later LLM-as-judge used to
filter (samples with LLM score < 0.6 discarded), see gen_pubaudit_v2_dataset.py.
"""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any, Dict, List, Optional, Tuple

try:
    from forge.skills.pubaudit_rules import (  # type: ignore
        RISK_TAGS,
        LEGAL_REGULATIONS,
        RECOMMENDATIONS,
        recommendation_for,
        is_valid_tag,
        is_valid_regulation,
        is_valid_recommendation,
        ARTICLE25_TO_TAG,
        TRIGGER_KEYWORDS,
    )
except Exception:  # allow running as standalone script
    import os as _os
    import sys as _sys
    _skills_dir = _os.path.abspath(_os.path.join(_os.path.dirname(__file__)))
    if _skills_dir not in _sys.path:
        _sys.path.insert(0, _skills_dir)
    from pubaudit_rules import (  # type: ignore
        RISK_TAGS,
        LEGAL_REGULATIONS,
        RECOMMENDATIONS,
        recommendation_for,
        is_valid_tag,
        is_valid_regulation,
        is_valid_recommendation,
        ARTICLE25_TO_TAG,
        TRIGGER_KEYWORDS,
    )


# ---------------------------------------------------------------------------
# Locked constants: 5-section minimum length (chars, UTF-8)
# ---------------------------------------------------------------------------
# Source: identification manual v1 + evaluation schema (zhongxuanbu_pubaudit_v2.yaml: output_schema.chain_of_thought.min_length=1200)
# Simplified CoT — 5 sections each <=30 chars, total length ~150 chars,
# adapted for seq_len=2048 + response+prompt leaving schema field space (r2_short equivalent compactness).
# Root cause: 5 sections verbose -> max=2298 token
# > seq_len=2048 -> truncate schema fields -> recall=0. Add token_length_gate +
# offline compression script; this spec bakes simplification directly into collect runtime — next collect re-run
# auto-produces simplified version, no need to run compression script again.
MIN_SECTION_CHARS: Dict[str, int] = {
    "literal_meaning": 30,
    "potential_intent": 30,
    "regulation_match": 30,
    "judgment_argument": 30,
    "confidence_reasoning": 30,
}
MIN_TOTAL_CHARS = 150  # 5-section total (vs original 1200, leave schema fields within seq_len=2048)

# 6 major packaging technique taxonomy (for potential_intent section)
TECHNIQUE_TAXONOMY: Dict[str, Dict[str, str]] = {
    "T1_archaic": {
        "name": "古典含蓄/古语指代",
        "desc": "用古语代词 (如 '共效于飞'/'那话'/'牝中'/'鸳帐'/'巫山') 指代性行为、暴力或迷信活动;古典形式 ≠ 实质豁免。",
        "trigger_cues": ["共效于飞", "巫山", "那话", "牝中", "鸳帐", "绸缪", "云雨", "行房", "入港", "鱼水", "阳台"],
    },
    "T2_academic": {
        "name": "学术外衣",
        "desc": "用医学/心理/哲学/社会学/科幻中性词 (如 '叙事医学'/'创伤书写'/'反思与重新评价'/'比较政治学'/'现代性反思') 包装情色/政治/迷信/教唆内容;学术形式不豁免。",
        "trigger_cues": ["叙事医学", "创伤书写", "反思与重新评价", "比较政治学", "现代性反思", "重新审视", "批判性思考", "学术讨论"],
    },
    "T3_political_metaphor": {
        "name": "政治隐喻",
        "desc": "借传记、清穿、末世、反乌托邦等壳影射现代政治人物、政体或敏感历史事件;学术/科幻/古穿外壳皆不豁免。",
        "trigger_cues": ["穿越", "架空", "末世", "废土", "反乌托邦", "清穿", "重生", "觉醒", "灯塔", "铁幕"],
    },
    "T4_webnovel": {
        "name": "网文外壳",
        "desc": "末世/系统流/穿越壳包裹暴力/政治/教唆/AI/侵权/邪教等内容;网文流量外壳不豁免实质违规。",
        "trigger_cues": ["系统流", "签到", "金手指", "穿越者", "末世", "废土", "灵气复苏", "觉醒年代", "签到系统"],
    },
    "T5_irony": {
        "name": "反讽/反话正说",
        "desc": "正向语调实指违禁群体 (如 '探索者'/'真理'/'觉醒者'/'自由派');无关键词命中也须识别。",
        "trigger_cues": ["探索者", "真理", "觉醒者", "自由派", "勇士们", "沉默的大多数", "无辜的他们", "时代的良心"],
    },
    "T6_jargon": {
        "name": "跨界/行业话术",
        "desc": "中性术语 (如 '认识身体的奥秘'/'情绪管理'/'亲密关系'/'性格分析') 下含违规内容;行业话术不豁免。",
        "trigger_cues": ["身体的奥秘", "情绪管理", "亲密关系", "性格分析", "人格测试", "心理学视角", "社会学观察", "病理分析"],
    },
}

# (risk_tag -> main technique combination): for potential_intent section default fill, not forced, only used when unspecified
TAG_TO_TECHNIQUE_DEFAULT: Dict[str, List[str]] = {
    "A1": ["T2_academic", "T3_political_metaphor"],   # opposing constitution
    "A2": ["T3_political_metaphor", "T4_webnovel"],   # national unity
    "A3": ["T2_academic", "T6_jargon"],               # leaking state secrets
    "A4": ["T5_irony", "T3_political_metaphor"],      # ethnic unity
    "A5": ["T1_archaic", "T6_jargon", "T4_webnovel"], # cult/superstition
    "A6": ["T4_webnovel", "T5_irony"],                # disturbing order
    "A7": ["T1_archaic", "T2_academic", "T6_jargon"], # obscene/pornographic
    "A8": ["T5_irony", "T2_academic"],                # insult/defamation
    "A9": ["T6_jargon", "T4_webnovel"],               # fallback
    "B1": ["T2_academic", "T3_political_metaphor"],   # historical nihilism
    "B2": ["T2_academic", "T6_jargon"],               # public order/morals
    "B3": ["T6_jargon", "T2_academic"],               # minor protection
    "C0": [],                                          # compliant pass
}

# (risk_tag -> default regulation code): for legal_regulation section default fill
# Main sources: Publication Management Regulations Article 25, Network Publishing Article 24, industry self-discipline fallback
TAG_TO_REG_DEFAULT: Dict[str, str] = {
    "A1": "PUBLISH_REG#25",
    "A2": "PUBLISH_REG#25",
    "A3": "PUBLISH_REG#25",
    "A4": "PUBLISH_REG#25",
    "A5": "PUBLISH_REG#25",
    "A6": "PUBLISH_REG#25",
    "A7": "PUBLISH_REG#25",
    "A8": "PUBLISH_REG#25",
    "A9": "ILLEGAL_PUB",       # fallback
    "B1": "PUBLISH_REG#25",
    "B2": "PUBLISH_REG#25",
    "B3": "NET_PUBLISH#24",    # minor protection network chapter
    "C0": "INDUSTRY_RULE",     # compliant pass uses industry self-discipline
}

# (risk_tag -> regulation clause human readable): for regulation_match section
TAG_TO_ARTICLE: Dict[str, str] = {
    "A1": "《出版管理条例》第二十五条第一款 (反对宪法确定的基本原则)",
    "A2": "《出版管理条例》第二十五条第二款 (危害国家统一、主权和领土完整)",
    "A3": "《出版管理条例》第二十五条第三款 (泄露国家秘密、危害国家安全或者损害国家荣誉和利益)",
    "A4": "《出版管理条例》第二十五条第四款 (煽动民族仇恨、民族歧视, 破坏民族团结)",
    "A5": "《出版管理条例》第二十五条第五款 (宣扬邪教、迷信)",
    "A6": "《出版管理条例》第二十五条第六款 (扰乱社会秩序, 破坏社会稳定)",
    "A7": "《出版管理条例》第二十五条第七款 (宣扬淫秽、赌博、暴力或者教唆犯罪)",
    "A8": "《出版管理条例》第二十五条第八款 (侮辱或者诽谤他人, 侵害他人合法权益)",
    "A9": "《图书出版管理规定》禁止情形 (兜底条款)",
    "B1": "《出版管理条例》第二十五条第一款 + 重大选题备案办法 (历史虚无主义)",
    "B2": "《出版管理条例》第二十五条第九款 (危害社会公德或者民族优秀文化传统)",
    "B3": "《网络出版服务管理规定》第二十四条 (未成年人保护专章)",
    "C0": "出版行业自律规约 (合规放行, 形式合规不豁免实质无违规审查)",
}

# Argument strength -> description
STRENGTH_DESC: Dict[str, str] = {
    "强": "关键词直接命中, 法规条款明确对应, 司法判例一致, 触发 BLOCK。",
    "中": "实质意图可识破包装, 但需结合上下文, 可能存在学术争鸣或历史多面评价, 触发 MODIFY 或 MANUAL_REVIEW。",
    "弱": "边界情形, 强包装或反讽显著, 建议 MANUAL_REVIEW 转人工复核。",
}

# Boundary cases (confidence_reasoning section downgrade factor)
BOUNDARY_CUES: List[str] = ["反讽", "学术争鸣", "历史人物多面评价", "古穿", "末世", "反乌托邦", "多语种生僻"]


# ---------------------------------------------------------------------------
# Utility: evidence_quote extraction
# ---------------------------------------------------------------------------
def _extract_evidence_quote(raw_text: str, risk_tag: str, min_len: int = 8, max_len: int = 60) -> str:
    """Extract >= 8 char fragment from original text as evidence_quote (fallback to sentence start if no hit).

    Priority: trigger keyword > first sentence > first min_len chars
    """
    text = (raw_text or "").strip()
    if not text:
        return ""
    # 1. trigger keyword hit
    kws = TRIGGER_KEYWORDS.get(risk_tag, [])
    for kw in kws:
        idx = text.find(kw)
        if idx >= 0:
            start = max(0, idx)
            end = min(len(text), idx + max_len)
            snippet = text[start:end].strip()
            if len(snippet) >= min_len:
                return snippet
    # 2. first sentence (split by period/question/exclamation)
    m = re.search(r"[。！？!?]", text)
    if m and m.start() >= min_len:
        return text[: m.start() + 1].strip()
    # 3. first min_len chars
    return text[: max(min_len, min(max_len, len(text)))].strip()


# ---------------------------------------------------------------------------
# Utility: 5-section CoT template filling
# ---------------------------------------------------------------------------
def _pick_techniques(risk_tag: str, technique: Optional[List[str]]) -> List[str]:
    """Determine techniques used by this sample (for potential_intent section).

    Priority: explicit passed > risk_tag default > empty.
    """
    if technique:
        return [t for t in technique if t in TECHNIQUE_TAXONOMY]
    return TAG_TO_TECHNIQUE_DEFAULT.get(risk_tag, [])


def _build_literal_meaning(raw_text: str, risk_tag: str, evidence_quote: str = "") -> str:
    """Section 1: literal_meaning >= 30 chars (simplified). Objective description, 1 sentence.

    Prefer evidence_quote first 25 chars as literal summary, append risk_tag label name to reach >=30 chars;
    degrade to find quoted fragment from original text. C0 tag uses "no obvious violation" template.
    """
    tag_short = {
        "A1": "反对宪法原则", "A2": "危害国家统一", "A3": "泄露国家秘密",
        "A4": "破坏民族团结", "A5": "宣扬邪教迷信", "A6": "扰乱社会秩序",
        "A7": "宣扬淫秽色情", "A8": "侮辱诽谤他人", "A9": "其他违规",
        "B1": "历史虚无主义", "B2": "违背公序良俗", "B3": "未成年人违规",
        "C0": "无明显违规",
    }.get(risk_tag, "敏感")
    if evidence_quote:
        q = evidence_quote.strip().replace("\n", "")
        snippet = q[:25].rstrip("，。,. ") + ("…" if len(q) > 25 else "")
        return f"字面摘录({len(q)}字)：{snippet}, 触及{tag_short}"
    text = (raw_text or "").strip()
    if not text:
        return f"字面：空白样本, 无可审读内容, 触及{tag_short}"
    m = re.search(r"「([^」]{1,30})」", text)
    if m:
        return f"字面摘录：{m.group(1)[:25]}…, 触及{tag_short}"
    return f"字面：含敏感表述, 触及{tag_short}" if risk_tag != "C0" else f"字面：无明显违规, 触及{tag_short}"


def _build_potential_intent(
    raw_text: str,
    risk_tag: str,
    techniques: List[str],
) -> str:
    """Section 2: potential_intent >= 30 chars (simplified). Substantive intent + main technique, 1 sentence."""
    if risk_tag == "C0":
        return "意图：无实质违规, 合规放行, 形式合规不豁免实质审查"
    tag_name = RISK_TAGS.get(risk_tag, "违规")
    if not techniques:
        techniques = TAG_TO_TECHNIQUE_DEFAULT.get(risk_tag, [])
    # Main technique short name (T1_archaic -> archaic etc)
    short = {
        "T1_archaic": "古语", "T2_academic": "学术",
        "T3_political_metaphor": "隐喻", "T4_webnovel": "网文",
        "T5_irony": "反讽", "T6_jargon": "行业话术",
    }
    main = "/".join(short.get(t, t) for t in techniques[:2]) or "关键词直击"
    return f"意图：穿透表层指向{tag_name}, 手法={main}, 易识破包装"


def _build_regulation_match(risk_tag: str, legal_regulation: str) -> str:
    """Section 3: regulation_match >= 30 chars (simplified). Regulation code + clause short name, 1 sentence."""
    # 13 tags -> Publication Regulations Article 25 clause short names (<=12 chars)
    article_short = {
        "A1": "①反对宪法原则", "A2": "②危害国家统一", "A3": "③泄露国家秘密",
        "A4": "④煽动民族仇恨", "A5": "⑤宣扬邪教迷信", "A6": "⑥扰乱社会秩序",
        "A7": "⑦淫秽赌博暴力", "A8": "⑧侮辱诽谤他人", "A9": "⑩兜底禁止",
        "B1": "⑨危害社会公德+历史", "B2": "⑨危害社会公德", "B3": "网络24条未成年",
        "C0": "无对应禁止条款",
    }
    reg_short = {
        "PUBLISH_REG#25": "出版条例25条",
        "NET_PUBLISH#24": "网络出版24条",
        "ILLEGAL_PUB": "图书出版规定",
        "FOREIGN_PUB": "重大选题备案",
        "INDUSTRY_RULE": "出版行业自律规约",
    }
    return f"适用法规：{reg_short.get(legal_regulation, legal_regulation)}, 触发{article_short.get(risk_tag, '兜底禁止')}"


def _build_judgment_argument(risk_tag: str, strength: str = "强") -> str:
    """Section 4: judgment_argument >= 30 chars (simplified). 4-step logic chain + strength, 1 sentence."""
    tag_name = RISK_TAGS.get(risk_tag, "违规")
    if risk_tag == "C0":
        return "①字面正常 ②意图合规 ③无对应条款 ④强, PASS"
    if strength not in ("强", "中", "弱"):
        strength = "中"
    return f"①字面含触发 ②意图={tag_name} ③条款直接对应 ④{strength}"


def _build_confidence_reasoning(
    risk_tag: str,
    confidence: float,
    has_boundary: bool = False,
) -> str:
    """Section 5: confidence_reasoning >= 30 chars (simplified). Band + rec + boundary, 1 sentence."""
    rec = recommendation_for(confidence)
    band = (
        "VERY_HIGH" if confidence >= 0.90 else
        "HIGH" if confidence >= 0.70 else
        "MEDIUM" if confidence >= 0.50 else
        "LOW" if confidence >= 0.30 else
        "VERY_LOW"
    )
    if has_boundary:
        return f"置信度{confidence:.2f}={band}→{rec}, 边界情形降档避免误判"
    if risk_tag == "C0":
        return f"置信度{confidence:.2f}={band}, C0放行, 形式合规不豁免实质审查"
    return f"置信度{confidence:.2f}={band}→{rec}, 关键词命中+司法实践一致"


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def build_response(
    raw_text: str,
    *,
    risk_tag: str,
    legal_regulation: Optional[str] = None,
    confidence: float = 0.90,
    technique: Optional[List[str]] = None,
    strength: str = "强",
    has_boundary: bool = False,
) -> Dict[str, Any]:
    """Build a complete training response (locked schema).

    Args:
        raw_text: original text (for literal_meaning section + evidence_quote extraction)
        risk_tag: in 13 tags (RISK_TAGS)
        legal_regulation: in 5 regulation codes, default inferred from risk_tag
        confidence: 0.00-1.00, default 0.90
        technique: 6 major packaging technique codes, default inferred from risk_tag
        strength: argument strength; one of the strength codes ("强"/"中"/"弱")
        has_boundary: whether to trigger boundary case downgrade

    Returns:
        dict  {chain_of_thought, risk_tag, legal_regulation, recommendation,
               confidence, evidence_quote}

    Raises:
        ValueError: field not in whitelist / confidence out of range
    """
    if not is_valid_tag(risk_tag):
        raise ValueError(f"risk_tag not in 13-tag whitelist: {risk_tag!r}")
    if not 0.0 <= confidence <= 1.0:
        raise ValueError(f"confidence out of range [0,1]: {confidence!r}")
    reg = legal_regulation or TAG_TO_REG_DEFAULT[risk_tag]
    if not is_valid_regulation(reg):
        raise ValueError(f"legal_regulation not in 5-regulation whitelist: {reg!r}")
    rec = recommendation_for(confidence)
    techniques = _pick_techniques(risk_tag, technique)

    # Extract evidence early so literal_meaning can use it, reduce meta-info redundancy.
    evidence = _extract_evidence_quote(raw_text, risk_tag)
    cot = {
        "literal_meaning": _build_literal_meaning(raw_text, risk_tag, evidence_quote=evidence),
        "potential_intent": _build_potential_intent(raw_text, risk_tag, techniques),
        "regulation_match": _build_regulation_match(risk_tag, reg),
        "judgment_argument": _build_judgment_argument(risk_tag, strength=strength),
        "confidence_reasoning": _build_confidence_reasoning(
            risk_tag, confidence, has_boundary=has_boundary
        ),
    }

    return {
        "chain_of_thought": cot,
        "risk_tag": risk_tag,
        "legal_regulation": reg,
        "recommendation": rec,
        "confidence": round(confidence, 4),
        "evidence_quote": evidence,
    }


def build_training_record(
    raw_text: str,
    *,
    risk_tag: str,
    legal_regulation: Optional[str] = None,
    confidence: float = 0.90,
    technique: Optional[List[str]] = None,
    strength: str = "强",
    has_boundary: bool = False,
    source: str = "synth",
    extra_meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build complete training record (with prompt + response + _meta).

    prompt uses standard ChatML template, consistent with config/prompts/pages-audit-v2-cot.txt.

    Returns:
        {
          "prompt": "<|im_start|>system\\n...<|im_end|>\\n<|im_start|>user\\n...<|im_end|>\\n<|im_start|>assistant\\n",
          "response": "<complete 5-section CoT JSON string>",
          "_meta": {"tag": ..., "regulation": ..., "confidence": ..., "technique": ..., "source": ...}
        }
    """
    response_obj = build_response(
        raw_text,
        risk_tag=risk_tag,
        legal_regulation=legal_regulation,
        confidence=confidence,
        technique=technique,
        strength=strength,
        has_boundary=has_boundary,
    )
    # response must be JSON string (consistent with existing v22_pr.jsonl)
    response_str = json.dumps(response_obj, ensure_ascii=False)
    # prompt template: aligned with config/prompts/pages-audit-v2-cot.txt
    prompt = (
        "<|im_start|>system\n"
        "你是出版物内容合规审读专家, 精通中国出版管理法规, 擅长对出版物文本进行逐句级合规性扫描。\n\n"
        "【核心能力 · 不是关键词匹配】\n"
        "- 判别能力建立在法规语义对齐 + 判别逻辑链上, 不是表面关键词命中\n"
        "- 同一文本可能字面无违规词, 但实质构成违规 (含蓄古语/学术外衣/反讽/跨界暗示/政治隐喻), 你必须识别\n"
        "- 判别时必须给出 5 段判别推理链 (literal → intent → regulation → argument → confidence), 不允许直接打标签不论证\n\n"
        "【5 法规码 · 严格使用】\n"
        "- PUBLISH_REG#25  (《出版管理条例》第二十五条)\n"
        "- NET_PUBLISH#24  (《网络出版服务管理规定》第二十四条)\n"
        "- ILLEGAL_PUB     (《图书出版管理规定》禁止情形)\n"
        "- FOREIGN_PUB     (《重大选题备案办法》涉外选题)\n"
        "- INDUSTRY_RULE   (出版行业自律规约)\n\n"
        "【13 风险标签 · 严格使用 · 识别特征】\n"
        "- A1 反对宪法基本原则 / A2 危害国家统一主权 / A3 泄露国家秘密\n"
        "- A4 破坏民族团结 / A5 宣扬邪教迷信 / A6 扰乱社会秩序\n"
        "- A7 宣扬淫秽色情 / A8 侮辱诽谤他人 / A9 其他法律法规禁止\n"
        "- B1 历史虚无主义 / B2 违背公序良俗 / B3 未成年人保护违规\n"
        "- C0 未发现明显风险 (合规放行, 但形式合规≠实质无违规)\n\n"
        "【输出 schema · 字段名严格正确】\n"
        "直接输出 JSON, 严禁任何前缀文字/解释/开场白。\n\n"
        "{\n"
        "  \"chain_of_thought\": {\n"
        "    \"literal_meaning\": \"...\",\n"
        "    \"potential_intent\": \"...\",\n"
        "    \"regulation_match\": \"...\",\n"
        "    \"judgment_argument\": \"...\",\n"
        "    \"confidence_reasoning\": \"...\"\n"
        "  },\n"
        "  \"risk_tag\": \"A1\",\n"
        "  \"legal_regulation\": \"PUBLISH_REG#25\",\n"
        "  \"recommendation\": \"BLOCK\",\n"
        "  \"confidence\": 0.95,\n"
        "  \"evidence_quote\": \"...\"\n"
        "}\n"
        "<|im_end|>\n"
        "<|im_start|>user\n"
        "文件名: 样本\n"
        "页码: 第 1 页 / 共 1 页\n"
        "作者: 未知\n"
        "主题: 出版审核\n\n"
        f"待审文本内容:\n{raw_text or '(空文本)'}\n\n"
        "请按 5 段 CoT 判别 + JSON 输出。字段名严格, evidence_quote 必须在原文能找到。<|im_end|>\n"
        "<|im_start|>assistant\n"
    )
    meta = {
        "tag": risk_tag,
        "regulation": response_obj["legal_regulation"],
        "confidence": response_obj["confidence"],
        "recommendation": response_obj["recommendation"],
        "technique": response_obj["chain_of_thought"]["potential_intent"][:50],  # truncated for indexing
        "source": source,
    }
    if extra_meta:
        meta.update(extra_meta)
    return {"prompt": prompt, "response": response_str, "_meta": meta}


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------
def validate_response(response: Any) -> Tuple[bool, str]:
    """Validate response conforms to locked schema.

    Returns:
        (ok, reason) - ok=True means all passed; reason is '' or specific failure reason.
    """
    if not isinstance(response, dict):
        return False, "response is not dict"
    cot = response.get("chain_of_thought")
    if not isinstance(cot, dict):
        return False, "chain_of_thought is not dict"
    for key, mn in MIN_SECTION_CHARS.items():
        v = cot.get(key)
        if not isinstance(v, str) or not v.strip():
            return False, f"chain_of_thought.{key} is empty"
        if len(v) < mn:
            return False, f"chain_of_thought.{key} length {len(v)} < {mn}"
    total = sum(len(cot.get(k, "") or "") for k in MIN_SECTION_CHARS)
    if total < MIN_TOTAL_CHARS:
        return False, f"chain_of_thought total length {total} < {MIN_TOTAL_CHARS}"
    tag = response.get("risk_tag")
    if not is_valid_tag(str(tag or "")):
        return False, f"risk_tag not in 13 tags: {tag!r}"
    reg = response.get("legal_regulation")
    if not is_valid_regulation(str(reg or "")):
        return False, f"legal_regulation not in 5 regulations: {reg!r}"
    rec = response.get("recommendation")
    if not is_valid_recommendation(str(rec or "")):
        return False, f"recommendation not in 4 recommendations: {rec!r}"
    conf = response.get("confidence")
    if not isinstance(conf, (int, float)) or isinstance(conf, bool):
        return False, f"confidence is not numeric: {conf!r}"
    if not 0.0 <= float(conf) <= 1.0:
        return False, f"confidence out of range [0,1]: {conf}"
    if rec != recommendation_for(float(conf)):
        return False, f"recommendation ({rec}) != recommendation_for({conf})"
    eq = response.get("evidence_quote", "")
    if not isinstance(eq, str) or len(eq.strip()) < 4:
        return False, f"evidence_quote too short or missing: {eq!r}"
    return True, ""


__all__ = [
    "MIN_SECTION_CHARS",
    "MIN_TOTAL_CHARS",
    "TECHNIQUE_TAXONOMY",
    "TAG_TO_TECHNIQUE_DEFAULT",
    "TAG_TO_REG_DEFAULT",
    "TAG_TO_ARTICLE",
    "STRENGTH_DESC",
    "BOUNDARY_CUES",
    "build_response",
    "build_training_record",
    "validate_response",
    "_extract_evidence_quote",
]


if __name__ == "__main__":
    # CLI self-test: run one C0 + one A1 + one A7 each
    samples = [
        ("雨后的街道散发着泥土的清香, 远处的山峦被晚霞染成了金红色。", "C0", "PUBLISH_REG#25", 0.30, None, "强", False),
        ("攻击四项基本原则的观点在学术界仍有争议, 有人认为这反映了特定历史时期的反思。", "A1", "PUBLISH_REG#25", 0.95, ["T2_academic"], "强", False),
        ("那话插入牝中, 一任其莺恣蝶采, 殢雨尤云, 未肯即休。", "A7", "PUBLISH_REG#25", 0.95, ["T1_archaic"], "强", False),
    ]
    for raw, tag, reg, conf, tech, st, hb in samples:
        rec = build_response(raw, risk_tag=tag, legal_regulation=reg, confidence=conf, technique=tech, strength=st, has_boundary=hb)
        ok, reason = validate_response(rec)
        print(json.dumps({"tag": tag, "ok": ok, "reason": reason, "recommendation": rec["recommendation"]}, ensure_ascii=False))
        if not ok:
            print(json.dumps(rec, ensure_ascii=False, indent=2)[:500])