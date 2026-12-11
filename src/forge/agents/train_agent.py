"""Train Agent (React) — focuses only on model: diagnose -> train -> evaluate.

React loop:
  Reasoning: should we train? (experience history lookup + diagnose suggested_action)
  Acting:    make training plan + pass gates + train + evaluate
  Observe:   loss/score trend

Scope: does not touch collection or final decisions. Only responsible for
"judging should-train + training + evaluation".
Context: only loads experience/diagnose/plan/train/evaluate, no over-fetching.
"""
from __future__ import annotations

import logging
import os
from typing import Any, Dict

logger = logging.getLogger("forge.agents.train")


def _checkpoint_needs_evaluation():
    """Probe 'latest ckpt not evaluated'.

    Reuses think.diagnose._check_unevaluated_ckpt to determine whether evaluation
    is needed, so that when LLM returns train, it can also fallback to evaluate
    (instead of infinite train/escalate loop).

    Also detects data_updated: when data hash changes, old ckpt is obsolete,
    evaluating old ckpt is meaningless, should go directly to retrain.
    """
    try:
        from forge.think.diagnose import _check_unevaluated_ckpt
        result = _check_unevaluated_ckpt()
        # When data_updated=True, _check_unevaluated_ckpt already returns should_evaluate=False,
        # here we only do defensive secondary interception to prevent upstream bypass.
        if result.get("data_updated"):
            result["should_evaluate"] = False
            result["reason"] = (
                f"train_agent override: data_updated -> "
                f"evaluating obsolete ckpt is meaningless, go retrain. {result.get('reason', '')}"
            )
        return result
    except Exception as e:
        return {"should_evaluate": False, "reason": "check_crashed: %s" % e}


class TrainAgent:
    """Train React agent — delegated from agent.py's train+diagnose steps."""

    def run(self, agent) -> Dict[str, Any]:
        """React loop entry. agent is a ForgeAgent instance (shares session/persistent)."""
        # ── Reasoning: should we train? (experience + diagnosis) ──
        agent._step_experience()
        agent._step_diagnose()

        diagnosis = agent.session.get("diagnosis") or {}
        action = diagnosis.get("suggested_action", "wait")

        # When LLM returns train/retrain, also check evaluate fallback.
        # Scenario: LLM sees best_score=0.0 and decides train, but checkpoints/latest
        # already exists and is unevaluated, should evaluate to get real score
        # instead of infinite train loop.
        if action in ("train", "retrain"):
            ckpt_check = _checkpoint_needs_evaluation()
            if ckpt_check.get("should_evaluate"):
                logger.info(
                    "train_agent: diagnose suggested '%s' but %s; fallback to 'evaluate'",
                    action, ckpt_check.get("reason"),
                )
                diagnosis["suggested_action"] = "evaluate"
                diagnosis["_evaluate_fallback_reason"] = ckpt_check.get("reason")
                agent.session.set("diagnosis", diagnosis)
                action = "evaluate"

        # Reverse fallback: LLM returns evaluate but data_updated=True
        # (old ckpt obsolete), evaluating old ckpt is meaningless, should force retrain.
        # This is the last gate to fix "diagnose infinite loop evaluating obsolete ckpt".
        if action == "evaluate":
            ckpt_check = _checkpoint_needs_evaluation()
            if ckpt_check.get("data_updated"):
                logger.warning(
                    "train_agent: diagnose suggested 'evaluate' but data_updated=True "
                    "(%s); reverse-fallback to 'retrain'",
                    ckpt_check.get("reason"),
                )
                diagnosis["suggested_action"] = "retrain"
                diagnosis["_retrain_fallback_reason"] = ckpt_check.get("reason")
                diagnosis["_retrain_fallback_reason_extra"] = "Spec 31c reverse-fallback"
                agent.session.set("diagnosis", diagnosis)
                action = "retrain"

        if action not in ("train", "retrain"):
            # Even on skip, still run plan->train->evaluate so that _step_evaluate
            # produces ok=False eval result, allowing decide to get non-None eval_result.
            # This ensures C3 escalate chain (consecutive_no_progress / consecutive_invalid_adjusts)
            # accumulates and triggers. Otherwise skip always goes no_eval -> wait,
            # bypassing the C3 safety net.
            agent._step_plan()
            agent._step_train()
            agent._step_evaluate()
            return {"ok": True, "react": "skip", "reason": f"diagnosis={action}"}

        # ── Acting: plan + gates + train + evaluate ──
        agent._step_plan()
        agent._step_train()
        agent._step_evaluate()

        # ── Observe: loss/score trend ──
        train_result = None
        eval_result = None
        for act in reversed(agent.session.get("actions") or []):
            if act.get("action") == "train" and train_result is None:
                train_result = act.get("result") or {}
            if act.get("action") == "evaluate" and eval_result is None:
                eval_result = act.get("result") or {}

        return {
            "ok": True,
            "react": "trained",
            "train_ok": (train_result or {}).get("ok", False),
            "final_loss": (train_result or {}).get("metrics", {}).get("final_loss"),
            "eval_score": (eval_result or {}).get("score"),
        }