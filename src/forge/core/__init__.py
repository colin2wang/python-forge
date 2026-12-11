"""Forge Core — shared infrastructure (state management / notification / metric registry).

Modules:
    - session_state    : ADK-style session state (data bus across agents)
    - persistent_state : cross-timer persistent state (training gates / flapping detection)
    - notify           : Feishu notifications + history fallback
    - metric_registry  : metric registry (eval_output_key -> goal_target_name mapping)
    - mlflow_gc        : MLflow experiment cleanup
"""

from .session_state import SessionState
from .persistent_state import PersistentState

__all__ = ["SessionState", "PersistentState"]