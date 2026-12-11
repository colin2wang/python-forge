"""Audit Agent (React) — focuses only on quality: decide/learn/correction.

React loop:
  Reasoning: target met? (best_score vs target + invalid-adjustment count)
  Acting:    decision (decide) + experience recording (learn)
  Observe:   correction signal (escalate/rollback/continue)

Scope: does not touch collection, training execution, or diagnosis. Only responsible
for "judging target met + issuing correction signal".
Context: only loads decide/learn, no over-fetching.
"""
from __future__ import annotations

import logging
from typing import Any, Dict

logger = logging.getLogger("forge.agents.audit")


class AuditAgent:
    """Audit React agent — delegated from agent.py's decide+learn steps."""

    def run(self, agent) -> Dict[str, Any]:
        """React loop entry. agent is a ForgeAgent instance (shares session/persistent)."""
        # ── Reasoning: target met? (check historical best_score first) ──
        prev_best = agent.persistent.data.get("best_score")
        prev_no_progress = agent.persistent.data.get("consecutive_no_progress", 0)

        # ── Acting: decision + learning ──
        agent._step_decide()
        agent._step_learn()

        # ── Observe: correction signal ──
        decision = None
        for act in reversed(agent.session.get("actions") or []):
            if act.get("action") == "decide":
                decision = act.get("result") or {}
                break

        return {
            "ok": True,
            "react": "audited",
            "decision": (decision or {}).get("decision"),
            "next_action": (decision or {}).get("next_action"),
            "best_score_before": prev_best,
            "best_score_after": agent.persistent.data.get("best_score"),
            "consecutive_no_progress_before": prev_no_progress,
            "consecutive_no_progress_after": agent.persistent.data.get("consecutive_no_progress"),
        }