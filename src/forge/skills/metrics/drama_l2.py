"""drama_l2.py — short-drama LLM-as-judge evaluator

Root cause of the L1 weakness: hook_strength expressed the pragmatic property of
a "hook" via keyword matching, causing Goodhart backlash (the model learns to
stuff literal words like "系统"/"打脸"/"重生" instead of writing a good hook).
Fix: qwen3:8b-64k acts as the LLM judge, scoring suspense/conflict/
expectation-subversion/information-gap/emotional-tension 0-5 and normalizing to 0-1.

This is the real implementation of level='L2'. The keyword version (drama_l1)
is kept as the offline fast fallback (level='L1').
"""
from __future__ import annotations

import json
from typing import Any, Dict, Optional

JUDGE_PROMPT = """你是短剧评审专家。对下面这段短剧脚本的创作质量打分。

短剧脚本:
{text}

请从以下维度打分(0-5, 5分最高):
1. hook_strength(钩子强度): 开头是否制造悬念/让人想继续看
2. twist_logic(反转合理性): 反转是否不突兀、有伏笔
3. dialogue_vividness(对话生动性): 对话是否短促、有冲突、有情绪

严格输出纯 JSON, 不要 markdown:
{{"hook_strength": 0-5, "twist_logic": 0-5, "dialogue_vividness": 0-5}}
"""


def _call_judge(text: str, model: str = "qwen3:8b-64k", timeout: int = 60) -> Optional[Dict[str, float]]:
    """Call the Ollama LLM judge."""
    try:
        import requests
        r = requests.post(
            "http://localhost:11434/api/generate",
            json={"model": model, "prompt": JUDGE_PROMPT.format(text=text[:1500]),
                  "stream": False, "format": "json",
                  "options": {"temperature": 0.3, "num_predict": 200}},
            timeout=timeout,
        )
        if r.status_code != 200:
            return None
        raw = r.json().get("response", "")
        data = json.loads(raw)
        # Normalize 0-5 -> 0-1
        return {k: round(float(v) / 5.0, 4) for k, v in data.items()
                if k in ("hook_strength", "twist_logic", "dialogue_vividness")}
    except Exception:
        return None


def evaluate_with_llm(text: str, model: str = "multi") -> Dict[str, Any]:
    """Multi-vendor judge evaluation of the short drama, returning metrics aligned
    with goal-2.0 metric names plus persisted evaluation logic.

    Uses DeepSeek/MiniMax/Kimi/MiMo 4-way judge cross-validation (replacing the
    original single qwen3:8b), and calls save_evaluation_log to persist each
    judge's reasoning to the store.
    """
    try:
        from forge.skills.metrics.multi_judge import judge_multi, save_evaluation_log
        dimensions = ["hook_strength", "twist_logic", "dialogue_vividness"]
        result = judge_multi(text, dimensions)
        if result.get("n_judges", 0) == 0:
            # All judges failed -> degrade to the L1 keyword version (fail-soft)
            from forge.skills.metrics.drama_l1 import evaluate_text
            l1 = evaluate_text(text)
            return {"metrics": l1, "level": "L1", "judge_model": None,
                    "hook_strength": l1.get("hook_strength", 0.0)}
        mean = result.get("mean", {})
        # Judges score 1-10 -> normalize to 0-1 to align with the goal metric
        metrics = {k: round(v / 10.0, 4) if isinstance(v, (int, float)) else 0.0
                   for k, v in mean.items()}
        save_evaluation_log(result, text)
        return {"metrics": metrics, "level": "L2", "judge_model": "multi",
                "hook_strength": metrics.get("hook_strength", 0.0),
                "consistency": result.get("consistency", {}),
                "n_judges": result.get("n_judges", 0)}
    except Exception:
        # Multi-judge exception -> degrade to L1
        from forge.skills.metrics.drama_l1 import evaluate_text
        l1 = evaluate_text(text)
        return {"metrics": l1, "level": "L1", "judge_model": None,
                "hook_strength": l1.get("hook_strength", 0.0)}


if __name__ == "__main__":
    sample = "林渊睁眼在医院病房，手机震动显示'你已死亡'，眼前浮现去年车祸现场。他发现自己重生回2010年，开始逆袭。"
    r = evaluate_with_llm(sample)
    print("LLM-as-judge evaluation:", json.dumps(r, ensure_ascii=False))