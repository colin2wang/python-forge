"""Collect Agent (React) — focuses only on data: collection/audit/cleaning.

React loop:
  Reasoning: is data sufficient? (total_count vs data_min_new)
  Acting:    if insufficient, make collection plan + execute collection pipeline
  Observe:   post-collection data state (total/indexed/quality)

Scope: does not touch training or decisions. Only ensures "usable training data exists".
Context: only loads data probe + collect skill + collection pipeline, no over-fetching.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, Tuple

logger = logging.getLogger("forge.agents.collect")


class CollectAgent:
    """Collect React agent — delegated from agent.py's three collection steps."""

    def run(self, agent) -> Dict[str, Any]:
        """React loop entry. agent is a ForgeAgent instance (shares session/persistent)."""
        # ── Acting: collection plan + execution ──
        # P1: collect-first order, collection runs before diagnose (diagnosis is empty at this point, by design).
        agent._step_plan_collection()
        agent._step_collect()

        # ── Observe: post-collection data state ──
        collect_plan = agent.session.get("collect_plan") or {}
        data = (agent.session.get("status") or {}).get("data") or {}
        skipped = collect_plan.get("skipped") or collect_plan.get("block_reason")
        if skipped or not collect_plan.get("feasible", False):
            return {
                "ok": True,
                "react": "skip",
                "reason": skipped or "collect not feasible",
                "total_count": data.get("total_count", 0),
            }
        return {
            "ok": True,
            "react": "collected",
            "total_count": data.get("total_count", 0),
            "new_count": data.get("new_count", 0),
            "quality": data.get("quality_distribution", {}),
        }