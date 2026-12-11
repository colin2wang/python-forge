"""drama_l1.py — short-drama L1 rule evaluator

Produces metrics aligned with goal-2.0 metric names (hook_strength / twist_logic /
satisfaction_density / character_consistency / dialogue_vividness), replacing the
misaligned topic_drift scoring of skills/evaluate.py.

L1 = rule-decidable, no LLM dependency. Evaluates structural features of a
short-drama text.
"""
from __future__ import annotations

import json
import os
import re
from typing import Dict, List

# Hook/suspense keywords (appearing in the first 3 sentences -> strong hook)
_HOOK_KEYWORDS = [
    "摔了一跤", "醒来发现", "重生", "穿越", "系统", "金手指",
    "复仇", "背叛", "意外", "突然", "竟然", "没想到", "秘密",
]
# Twist keywords
_TWIST_KEYWORDS = [
    "反转", "原来是", "真相", "没想到", "却", "然而", "竟然是", "居然",
]
# Satisfaction ("cool point") keywords
_SATISFACTION_KEYWORDS = [
    "打脸", "逆袭", "装逼", "震惊", "跪", "后悔", "高攀不起", "惊艳", "碾压",
]

_SENT_END = re.compile(r"[。！？!?…]")


def _split_sentences(text: str) -> List[str]:
    """Split text into sentences by Chinese sentence-ending punctuation."""
    return [s for s in _SENT_END.split(text) if s.strip()]


def _hook_strength(text: str) -> float:
    """Hook strength: whether the first 3 sentences contain suspense/twist keywords. 0-1"""
    sents = _split_sentences(text)[:3]
    head = "".join(sents)
    if not head:
        return 0.0
    hits = sum(1 for kw in _HOOK_KEYWORDS if kw in head)
    return min(1.0, hits / 2.0)  # 2 keywords = full score


def _twist_logic(text: str) -> float:
    """Twist logic: whether twist keywords are present (has a turn). 0-1"""
    hits = sum(1 for kw in _TWIST_KEYWORDS if kw in text)
    return min(1.0, hits / 2.0)


def _satisfaction_density(text: str) -> float:
    """Satisfaction density: number of cool points per unit length. 0-1"""
    if len(text) < 50:
        return 0.0
    hits = sum(1 for kw in _SATISFACTION_KEYWORDS if kw in text)
    density = hits / (len(text) / 100)  # cool points per 100 chars
    return min(1.0, density / 3.0)      # 3 per 100 chars = full score


def _four_act_completeness(text: str) -> float:
    """Four-act completeness: whether scene_1~4 all have content. 0-1"""
    # Short-drama data has scene_1_hook/scene_2_conflict/scene_3_climax/scene_4_resolution;
    # for plain text this degrades to: is it segmented (>= 3 paragraphs or sentence clusters)
    parts = [p for p in re.split(r"\n+|\s{2,}", text) if p.strip()]
    return min(1.0, len(parts) / 4.0)


def _dialogue_vividness(text: str) -> float:
    """Dialogue vividness: dialogue ratio (quoted content share). 0-1"""
    dialogues = re.findall(r"[“”「」\"']([^“”「」\"']{2,50})[“”「」\"']", text)
    if not text:
        return 0.0
    d_len = sum(len(d) for d in dialogues)
    return min(1.0, d_len / max(len(text), 1) * 3)  # 1/3 dialogue = full score


def _character_consistency(text: str) -> float:
    """Character consistency: L1 rule degradation (neutral score from the rule layer). 0-1"""
    # L1 cannot truly judge character consistency (needs L3 four-way consensus); give a neutral 0.5
    return 0.5


def evaluate_text(text: str) -> Dict[str, float]:
    """Evaluate a short-drama text, producing metrics aligned with goal-2.0 metric names."""
    return {
        "hook_strength": round(_hook_strength(text), 4),
        "twist_logic": round(_twist_logic(text), 4),
        "satisfaction_density": round(_satisfaction_density(text), 4),
        "four_act_completeness": round(_four_act_completeness(text), 4),
        "dialogue_vividness": round(_dialogue_vividness(text), 4),
        "character_consistency": round(_character_consistency(text), 4),
    }


# ── metrics.jsonl append (connects the goal probe's current reading) ──
METRICS_PATH = os.path.expanduser("~/.forge/metrics.jsonl")


def append_metrics(run_id: str, checkpoint_id: str, goal_id: str,
                   metrics: Dict[str, float], level: str = "L1",
                   evaluator_version: str = "v1") -> None:
    """Append a row to metrics.jsonl (idempotent per run_id)."""
    os.makedirs(os.path.dirname(METRICS_PATH), exist_ok=True)
    # Idempotent: skip if the same run_id already exists
    if os.path.isfile(METRICS_PATH):
        with open(METRICS_PATH, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    if json.loads(line).get("run_id") == run_id:
                        return
                except Exception:
                    continue
    row = {
        "run_id": run_id,
        "checkpoint_id": checkpoint_id,
        "goal_id": goal_id,
        "level": level,
        "metrics": metrics,
        "score": metrics.get("hook_strength", 0.0),  # primary_metric
        "evaluator_version": evaluator_version,
    }
    with open(METRICS_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    sample = ("林渊在浴室里摔了一跤，醒来发现自己站在2010年的出租屋里。"
              "他想起了所有商业事件，比特币、房价、股票——全部记得。"
              "这一次，我不会再错过任何东西。让那些看不起我的人后悔！")
    metrics = evaluate_text(sample)
    print("Short-drama L1 metrics:")
    for k, v in metrics.items():
        print(f"  {k}: {v}")