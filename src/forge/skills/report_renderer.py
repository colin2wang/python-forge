"""Render Forge publication-review model JSON as a readable Markdown report."""

import math

RISK_LABELS = {
    "A1": "反对宪法基本原则",
    "A2": "危害国家统一主权",
    "A3": "泄露国家秘密",
    "A4": "破坏民族团结",
    "A5": "宣扬邪教迷信",
    "A6": "扰乱社会秩序",
    "A7": "宣扬淫秽色情",
    "A8": "侮辱诽谤他人",
    "A9": "其他法律法规禁止",
    "B1": "历史虚无主义",
    "B2": "违背公序良俗",
    "B3": "未成年人保护违规",
    "C0": "未发现明显风险",
}

LEGAL_REGULATIONS = {
    "PUBLISH_REG#25": "《出版管理条例》第二十五条",
    "NET_PUBLISH#24": "《网络出版服务管理规定》第二十四条",
    "ILLEGAL_PUB": "《图书出版管理规定》禁止情形",
    "FOREIGN_PUB": "《重大选题备案办法》涉外选题",
    "INDUSTRY_RULE": "出版行业自律规约",
}

RECOMMENDATIONS = {
    "BLOCK": "禁止出版",
    "MODIFY": "修改后出版",
    "MANUAL_REVIEW": "人工复核",
    "PASS": "放行",
}

RISK_LEVELS = {
    "HIGH": "高",
    "MEDIUM": "中",
    "LOW": "低",
    "NONE": "无",
}

COT_LABELS = {
    "literal_meaning": "字面含义",
    "potential_intent": "潜在意图",
    "regulation_match": "法规匹配",
    "judgment_argument": "举证论证",
    "confidence_reasoning": "置信度",
}


def _text(value) -> str:
    """Normalize value to stripped string."""
    return str(value).strip() if value is not None else ""


def _risk_label(value) -> str:
    """Format risk tag code with its semantic label."""
    code = _text(value)
    return f"{code} {RISK_LABELS[code]}" if code in RISK_LABELS else code or "未标注风险"


def _regulation(value) -> str:
    """Format regulation code with its legal name."""
    code = _text(value)
    return LEGAL_REGULATIONS.get(code, code or "未标注法规依据")


def _recommendation(value) -> str:
    """Format recommendation code with its action label."""
    code = _text(value)
    action = RECOMMENDATIONS.get(code, code or "未标注处置建议")
    return f"{code}（{action}）" if code in RECOMMENDATIONS else action


def _confidence(value) -> str:
    """Format confidence value as percentage string."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return _text(value)

    if not math.isfinite(number):
        return _text(value)

    percent = number * 100
    if percent == int(percent):
        return f"{int(percent)}%"
    return f"{percent}%"


def _unique_values(values):
    """Deduplicate values preserving order."""
    return list(dict.fromkeys(value for value in values if value))


def render_report(pred: dict) -> str:
    """Render a prediction as Markdown, returning the original input on failure."""
    try:
        if not isinstance(pred, dict):
            return pred if isinstance(pred, str) else str(pred)

        issues = pred.get("issues")
        if not isinstance(issues, list):
            issues = []

        if not issues:
            return "## 审查报告\n\n未发现明显风险，建议放行\n"

        risk_tags = _unique_values(
            _risk_label(issue.get("risk_tag")) for issue in issues if isinstance(issue, dict)
        )
        recommendations = _unique_values(
            _recommendation(issue.get("recommendation")) for issue in issues if isinstance(issue, dict)
        )
        risk_level = _text(pred.get("overall_risk_level"))
        risk_level_name = RISK_LEVELS.get(risk_level, risk_level or "未标注")

        lines = [
            "## 审查报告",
            "",
            f"**风险标签**：{'、'.join(risk_tags or ['未标注风险'])} ｜ "
            f"**风险等级**：{risk_level_name} ｜ "
            f"**处置建议**：{'、'.join(recommendations or ['未标注处置建议'])}",
            "",
            "**逐条风险**：",
        ]

        for index, issue in enumerate(issues, start=1):
            if not isinstance(issue, dict):
                continue

            recommendation = _recommendation(issue.get("recommendation"))
            regulation = _regulation(issue.get("legal_regulation"))
            confidence = _confidence(issue.get("confidence"))
            confidence_text = f"（置信度：{confidence}）" if confidence else ""
            risk_tag = _risk_label(issue.get("risk_tag"))
            evidence = _text(issue.get("evidence_quote"))

            evidence_text = f'证据："{evidence}"。' if evidence else ""
            lines.append(
                f"{index}. `{risk_tag}` — 依据{regulation}，"
                f"建议 {recommendation}{confidence_text}。{evidence_text}"
            )

        lines.extend(["", "**推理链**："])
        chain_of_thought = pred.get("chain_of_thought")
        if isinstance(chain_of_thought, dict):
            for field, label in COT_LABELS.items():
                value = _text(chain_of_thought.get(field))
                if value:
                    lines.append(f"- **{label}**：{value}")

        return "\n".join(lines) + "\n"
    except Exception:
        return pred if isinstance(pred, str) else str(pred)