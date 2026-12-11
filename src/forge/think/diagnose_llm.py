#!/usr/bin/env python3
"""think/diagnose_llm.py — Forge LLM-based diagnosis

Replaces the diagnose.py stub (original: return 'degrade' + 'wait' default).

Uses DeepSeek V4 Pro as the primary brain.
endpoint: https://api.deepseek.com/anthropic/v1/messages
model: deepseek-v4-pro

Reuses skills/metrics/multi_judge.call_deepseek (key from DEEPSEEK_KEY env var,
loaded from ~/.forge/.judge_env at startup).

Behavior: uses 8-probe status + training_history to call LLM -> outputs action (train/retrain/wait/escalate/none) + reasoning.
"""
from __future__ import annotations
import json
from typing import Any, Dict, List

try:
    from forge.skills.metrics.multi_judge import call_deepseek
except Exception:
    call_deepseek = None  # degrade on import failure, diagnose() returns degrade/wait


DIAGNOSIS_PROMPT = """You are the Forge training Agent diagnosis LLM. Forge is a 24x7 automatic LoRA training LoopAgent.

Current 8-probe status:
{status}

Recent training history (last 3):
{history}

Data status (strong signal):
{data_drift}

Determine (1 sentence): what action should be taken now?
action in {{train, retrain, wait, none, escalate, evaluate}}

Decision priority:
0. **Strong signal: data_updated=true** -> **force retrain** (do NOT evaluate!). Reason: old ckpt was trained on old data, data has been updated ->
   old ckpt will inevitably overfit/distribution-shift -> evaluating old ckpt gives meaningless score, should directly retrain with new data.
   Even if checkpoints/latest exists + best_score=0.0 + training_history empty, must retrain (overrides rule 1).
1. If checkpoints/latest exists and best_score=0.0 and training_history empty -> **evaluate** (only when data_updated=false)
2. If checkpoints/latest exists and ckpt is newer than last evaluation -> **evaluate** (only when data_updated=false)
3. If GPU OOM / training failed multiple times -> escalate
4. If goal already met (best_score >= threshold) -> wait
5. If data not ready or daily training cooldown not elapsed -> wait
6. Otherwise -> train / retrain (based on whether best_score improved)

Also explain:
- Root cause (1 sentence)
- Fix plan (1 sentence)
- Whether to trigger escalate (1 sentence, yes/no + reason)"""


def diagnose(status: Dict, history: List[Dict]) -> Dict[str, Any]:
    """Main entry: call DeepSeek V4 Pro API for diagnosis.

    Returns:
        {
            "diagnosis_source": "llm" | "degrade" | "error" | "override",
            "action": "train" | "retrain" | "wait" | "none" | "escalate" | "evaluate",
            "reasoning": str,
            "root_cause": str,
            "fix": str,
            "escalate": bool,
            "data_updated": bool,
        }

    Fix for "diagnose infinite loop evaluating obsolete ckpt":
      1. FORGE_FORCE_TRAIN=1 env flag -> force retrain (skip LLM, user manual override).
      2. data_updated=True -> skip LLM, directly return retrain (avoid LLM seeing best_score=0.0 and choosing evaluate).
         Data path resolution matches _train_subprocess.py: FORGE_TRAINING_DATA env > latest cleaned/*.jsonl.
         Hash comparison: current data sha256 vs ckpt metrics.json dataset_hash.
    """
    # FORGE_FORCE_TRAIN=1 -> force retrain, skip LLM
    try:
        import os as _os
        if _os.environ.get("FORGE_FORCE_TRAIN", "").strip() in ("1", "true", "yes"):
            return {
                "diagnosis_source": "override",
                "action": "retrain",
                "reasoning": (
                    "FORGE_FORCE_TRAIN=1 set -> force retrain (skip LLM, "
                    "user explicit override)"
                ),
                "escalate": False,
                "data_updated": True,
                "_forced": True,
            }
    except Exception:
        pass

    # Probe data_updated (reuse think.diagnose._check_unevaluated_ckpt,
    # internally already _detect_data_drift computes hash; when data_updated=True sets should_evaluate=False).
    _data_drift: Dict[str, Any] = {"data_updated": False, "reason": "check_unavailable"}
    try:
        from forge.think.diagnose import _check_unevaluated_ckpt
        _ckpt_check = _check_unevaluated_ckpt()
        _data_drift["data_updated"] = bool(_ckpt_check.get("data_updated", False))
        _data_drift["reason"] = _ckpt_check.get("reason", "")
    except Exception as _e:
        _data_drift["reason"] = f"check_crashed: {type(_e).__name__}: {_e}"

    # Strong signal: data_updated=True -> directly retrain, skip LLM.
    # This is the key fix for "LLM sees best_score=0.0 and infinite-loops evaluating obsolete ckpt".
    if _data_drift["data_updated"]:
        return {
            "diagnosis_source": "override",
            "action": "retrain",
            "reasoning": (
                f"data_updated=true -> ckpt obsolete, force retrain (skip LLM). "
                f"reason: {_data_drift['reason']}"
            ),
            "root_cause": "training data hash != checkpoint dataset_hash (data drift)",
            "fix": "retrain with new data; old checkpoint is overfit to obsolete distribution",
            "escalate": False,
            "data_updated": True,
            "_forced": True,
        }

    try:
        if call_deepseek is None:
            return {"diagnosis_source": "degrade", "action": "wait", "reasoning": "multi_judge import failed, fall through to wait"}
        # Inject data_drift block into prompt so LLM also knows clearly (double insurance:
        # override already intercepted above, even if LLM path is reached, prompt still carries data_updated=false state).
        _data_drift_block = (
            f"data_updated={str(_data_drift.get('data_updated')).lower()} "
            f"({_data_drift.get('reason', '')})"
        )
        prompt = DIAGNOSIS_PROMPT.format(
            status=json.dumps(status, ensure_ascii=False, indent=2)[:2000],
            history=json.dumps(history, ensure_ascii=False, indent=2)[:1500],
            data_drift=_data_drift_block,
        )
        content = call_deepseek([{"role": "user", "content": prompt}], max_tokens=1024)
        if not content:
            return {"diagnosis_source": "degrade", "action": "wait", "reasoning": "deepseek API not available, fall through to wait"}
        # Parse (LLM may return text with explanation, simplified handling)
        import re
        action = "wait"
        # Priority: evaluate > escalate > retrain > train > wait > none (LLM easily confuses train/retrain)
        for a in ("evaluate", "escalate", "retrain", "train", "wait", "none"):
            if a in content.lower():
                action = a
                break
        return {
            "diagnosis_source": "llm",
            "action": action,
            "reasoning": content[:1500],
            "escalate": "escalate" in content.lower() or "yes" in content.lower()[:200],
            "data_updated": False,
        }
    except Exception as e:
        return {"diagnosis_source": "error", "action": "wait", "reasoning": f"diagnose_llm crashed: {e}"}