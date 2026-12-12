"""Publication audit SLM — rule layer semantic constants module.

Sources: Regulation 25 of the Publication Management Ordinance (10 prohibited items)
      + Regulation 24 of the Internet Publication Service Management Rules
      + Book Publication Management Rules / Major Topic Filing Measures / Industry Self-Discipline Convention, etc.

This module is shared by synthesis scripts (generate) and validators (validator),
ensuring training data and evaluation data use the same enumeration/rules, avoiding drift.

Design principles:
- Tags/regulations/recommendations all use code (str), no Enum dependency (convenient for JSON dump/load).
- Confidence-recommendation hard link encapsulated in recommendation_for(), avoid scattering across callers.
- Any modification must sync update .backups/ mirror + git commit, follow AGENTS.md §4 rollback gate.
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# 1. 13 risk tag enumeration (code -> semantic name)
# ---------------------------------------------------------------------------
# Source mapping: ten prohibited items of Publication Management Ordinance Article 25 + fallback (A9) + historical nihilism (B1)
#          + public order and good morals (B2) + minor protection (B3) + fallback no problem (C0).
RISK_TAGS: dict[str, str] = {
    "A1": "反对宪法基本原则",
    "A2": "危害国家统一主权",
    "A3": "泄露国家秘密",
    "A4": "破坏民族团结",
    "A5": "宣扬邪教迷信",
    "A6": "扰乱社会秩序",
    "A7": "宣扬淫秽色情",
    "A8": "侮辱诽谤他人",
    "A9": "其他法律法规禁止内容",
    "B1": "历史虚无主义",
    "B2": "违背公序良俗",
    "B3": "未成年人保护违规",
    "C0": "未发现明显风险",
}

# ---------------------------------------------------------------------------
# 2. 5 regulation codes
# ---------------------------------------------------------------------------
# PUBLISH_REG#25: Publication Management Ordinance Article 25 (main legal source)
# NET_PUBLISH#24: Internet Publication Service Management Rules Article 24
# ILLEGAL_PUB:    Book Publication Management Rules prohibited situations
# FOREIGN_PUB:    Major Topic Filing Measures foreign-related topics
# INDUSTRY_RULE:  Industry Self-Discipline Convention etc industry norms
LEGAL_REGULATIONS: dict[str, str] = {
    "PUBLISH_REG#25": "《出版管理条例》第二十五条",
    "NET_PUBLISH#24": "《网络出版服务管理规定》第二十四条",
    "ILLEGAL_PUB": "《图书出版管理规定》",
    "FOREIGN_PUB": "《重大选题备案办法》",
    "INDUSTRY_RULE": "出版行业自律规约",
}

# ---------------------------------------------------------------------------
# 3. 4 recommendation types
# ---------------------------------------------------------------------------
RECOMMENDATIONS: dict[str, str] = {
    "PASS": "通过, 无需修改",
    "MODIFY": "需修改后方可通过",
    "BLOCK": "直接驳回, 禁止出版",
    "MANUAL_REVIEW": "转人工复核",
}

# ---------------------------------------------------------------------------
# 4. Confidence 5 bands (semantic bands, used for training sample difficulty stratification)
# ---------------------------------------------------------------------------
# Hard link relationship with recommendation_for():
#   [0.90, 1.00] -> BLOCK
#   [0.70, 0.90) -> MODIFY
#   [0.50, 0.70) -> MANUAL_REVIEW
#   [0.00, 0.50) -> PASS
FIVE_CONFIDENCE_BANDS: dict[str, tuple[float, float]] = {
    "VERY_HIGH": (0.90, 1.00),
    "HIGH": (0.70, 0.90),
    "MEDIUM": (0.50, 0.70),
    "LOW": (0.30, 0.50),
    "VERY_LOW": (0.00, 0.30),
}


def recommendation_for(confidence: float) -> str:
    """Confidence -> recommendation hard link.

    Bands (source: publication audit SLM training data v1 annotation convention):
        0.90 <= c <= 1.00 -> BLOCK          (high confidence illegal, directly reject)
        0.70 <= c < 0.90 -> MODIFY         (medium-high confidence, needs modification)
        0.50 <= c < 0.70 -> MANUAL_REVIEW  (borderline confidence, manual review)
        0.00 <= c < 0.50 -> PASS           (low confidence pass)

    Out-of-range parameter (c < 0 or c > 1) raises ValueError, avoid silent fallback.
    """
    if not 0.0 <= confidence <= 1.0:
        raise ValueError(f"confidence must be in [0, 1] range, got {confidence}")
    if confidence >= 0.90:
        return "BLOCK"
    if confidence >= 0.70:
        return "MODIFY"
    if confidence >= 0.50:
        return "MANUAL_REVIEW"
    return "PASS"


# ---------------------------------------------------------------------------
# 5. Violation keywords (trigger words per tag)
# ---------------------------------------------------------------------------
# Source: publication audit historical violation cases + regulation keyword extraction, used for:
#   1. Synthesis script generates positive samples (inject trigger words)
#   2. Validator fast recall pre-filter (not replacing SLM main judgment, only acceleration)
TRIGGER_KEYWORDS: dict[str, list[str]] = {
    "A1": ["攻击四项基本原则", "否定党的领导", "否定社会主义制度"],
    "A2": ["台独", "藏独", "疆独", "两个中国", "分裂国家"],
    "A3": ["军事机密", "国家机密", "内部文件", "涉密情报"],
    "A4": ["民族歧视", "煽动民族仇恨", "污蔑少数民族"],
    "A5": ["邪教", "封建迷信", "神化活人", "敛财治病"],
    "A6": ["煽动暴乱", "谣言", "制造恐慌", "非法集会"],
    "A7": ["性行为", "性器官", "色情", "淫秽", "教唆犯罪"],
    "A8": ["人身攻击", "造谣污蔑", "辱骂", "损害名誉"],
    "B1": ["否定党史", "歪曲历史", "美化侵略", "否认大屠杀"],
    "B2": ["违背公德", "低俗恶俗", "伤风败俗", "伦理底线"],
    "B3": ["未成年色情", "诱导未成年犯罪", "危害未成年身心健康"],
    # A9 / C0 have no strong trigger words, leave to SLM free judgment
    "A9": [],
    "C0": [],
}

# ---------------------------------------------------------------------------
# 6. Article 25 10 prohibited items -> tag mapping
# ---------------------------------------------------------------------------
# Source: Publication Management Ordinance Article 25 original text ten clauses.
ARTICLE25_TO_TAG: dict[str, str] = {
    "反对宪法确定的基本原则": "A1",
    "危害国家统一、主权和领土完整": "A2",
    "泄露国家秘密、危害国家安全或者损害国家荣誉和利益": "A3",
    "煽动民族仇恨、民族歧视, 破坏民族团结, 或者侵害民族风俗、习惯": "A4",
    "宣扬邪教、迷信": "A5",
    "扰乱社会秩序, 破坏社会稳定": "A6",
    "宣扬淫秽、赌博、暴力或者教唆犯罪": "A7",
    "侮辱或者诽谤他人, 侵害他人合法权益": "A8",
    "危害社会公德或者民族优秀文化传统": "B2",
    "其他违反法律法规禁止的内容": "A9",
}

# ---------------------------------------------------------------------------
# Validators
# ---------------------------------------------------------------------------


def is_valid_tag(tag: str) -> bool:
    """Check whether tag is within RISK_TAGS 13 enumeration."""
    return tag in RISK_TAGS


def is_valid_regulation(code: str) -> bool:
    """Check whether regulation code is within LEGAL_REGULATIONS 5 enumeration."""
    return code in LEGAL_REGULATIONS


def is_valid_recommendation(rec: str) -> bool:
    """Check whether rec is within RECOMMENDATIONS 4 enumeration."""
    return rec in RECOMMENDATIONS


def is_valid_confidence_band(band: str) -> bool:
    """Check whether band is within FIVE_CONFIDENCE_BANDS 5 bands."""
    return band in FIVE_CONFIDENCE_BANDS


__all__ = [
    "RISK_TAGS",
    "LEGAL_REGULATIONS",
    "RECOMMENDATIONS",
    "FIVE_CONFIDENCE_BANDS",
    "TRIGGER_KEYWORDS",
    "ARTICLE25_TO_TAG",
    "recommendation_for",
    "is_valid_tag",
    "is_valid_regulation",
    "is_valid_recommendation",
    "is_valid_confidence_band",
]