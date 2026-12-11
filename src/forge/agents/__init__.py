"""Forge multi-agent team — Plan B (main loop delegates to sub-agents).

Three React agents, each with independent responsibility and bounded context:
  - CollectAgent: collect (is data sufficient? -> collect -> observe data quality)
  - TrainAgent:   train (should we train? -> train + evaluate -> observe loss/score)
  - AuditAgent:   audit (target met? -> gates + decide + learn -> observe correction signal)

Communication: via shared session (whiteboard) + persistent (source of truth) + experience.db (experience).
Each agent's run() is a React loop: Reasoning -> Acting -> Observe.
"""
from .collect_agent import CollectAgent
from .train_agent import TrainAgent
from .audit_agent import AuditAgent

__all__ = ["CollectAgent", "TrainAgent", "AuditAgent"]