"""
session_state.py — Forge ADK Session State management

Corresponds to ADK concept: session.state — shared whiteboard for cross-agent data passing.
Each systemd timer trigger creates a new session; not persisted across rounds.

session.state = {
    "round": 0,                 # current Loop iteration count
    "state_phase": "IDLE",      # PRD §4.3 state machine: IDLE|PLANNING|TRAINING|EVAL|ADJUSTING|WAITING|ESCALATE
    "status": {},               # real-time status collected by SenseAgent
    "experience": [],           # experience retrieved by ExperienceAgent
    "diagnosis": {},             # DiagnoseAgent output (LLM or degrade())
    "plan": {},                 # training plan from PlanAgent
    "actions": [],              # list of operations executed by ActAgent
    "exit_reason": None,        # reason LoopAgent exited
    "degraded": False,          # whether in degraded mode
    "llm_unreachable": True,    # whether LLM is unreachable (affects notification and downstream stages)
}
"""

from typing import Any


class SessionState:
    """ADK-style session state. Each systemd timer cycle creates a new instance."""

    VALID_PHASES = {"IDLE", "PLANNING", "TRAINING", "EVAL",
                    "ADJUSTING", "WAITING", "ESCALATE"}

    def __init__(self):
        """Initialize with default empty state."""
        self.reset()

    def reset(self):
        """Reset to initial state (called at the start of a new timer cycle)."""
        self.data = {
            "round": 0,
            "state_phase": "IDLE",
            "status": {},
            "experience": [],
            "diagnosis": {},
            "plan": {},
            "actions": [],
            "exit_reason": None,
            "degraded": False,
            "llm_unreachable": True,
        }

    def get(self, key: str, default: Any = None) -> Any:
        """Get a value from session state by key."""
        return self.data.get(key, default)

    def set(self, key: str, value: Any):
        """Set a value in session state by key."""
        self.data[key] = value

    def transition_to(self, phase: str):
        """Transition the state machine to a valid phase. Raises ValueError on invalid phase."""
        if phase not in self.VALID_PHASES:
            raise ValueError(f"invalid phase: {phase} (valid: {sorted(self.VALID_PHASES)})")
        self.data["state_phase"] = phase

    @property
    def round(self) -> int:
        """Return the current loop iteration count."""
        return self.data.get("round", 0)

    @property
    def status_summary(self) -> str:
        """Compiled status view — ADK principle 2: context is a compiled view.

        Currently only displays GPU status (the only connected probe).
        Will be extended after all 6 probes are integrated.
        """
        status = self.data.get("status", {})
        lines = []

        gpu = status.get("gpu", {})
        if gpu:
            avail = gpu.get("vram_avail_gb", "?")
            used = gpu.get("vram_used_gb", "?")
            total = gpu.get("vram_total_gb", "?")
            temp = gpu.get("temp_c", "?")
            util = gpu.get("util_pct", "?")
            lines.append(
                f"GPU: {util}% util, {temp}°C, VRAM {used}/{total}GB ({avail}GB free)"
            )
        else:
            lines.append("GPU: ❓ not sensed (sense() not yet run)")

        phase = self.data.get("state_phase", "IDLE")
        lines.append(f"State machine: {phase}")
        lines.append(f"Degraded: {self.data.get('degraded', False)}")

        return "\n".join(lines)