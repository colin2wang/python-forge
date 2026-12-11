"""
persistent_state.py — cross-timer-cycle persistent state management (Forge)

Field definitions based on PRD §4.3, §6, §7:
  - last_run / last_run_status         : last/current run metadata
  - consecutive_failures              : consecutive failure count (state_machine flapping detection)
  - daily_training_count              : daily training count (H4 fix: cap at 5)
  - last_train_ts                     : last training timestamp (H4 fix: min cooldown 2h)
  - training_history                  : training record list (used by is_flapping + C3 oscillation detection)
  - flapping_history / last_3_states  : rolling window pattern recognition
  - goal_id / goal_history            : current goal and change history

Atomic write (H1 fix): .tmp -> os.replace()
Daily reset: today_restarts / daily_training_count reset when date changes.

Usage:
    state = PersistentState("~/.forge/persistent_state.json")
    state.load()
    state.data["daily_training_count"] += 1
    state.save()
"""

import json
import os
import time
from datetime import datetime


class PersistentState:
    """Persistent state across timer invocations. Reads/writes a JSON file."""

    DEFAULT = {
        "last_run": None,
        "last_run_status": None,         # "ok" | "degraded" | "error"
        "consecutive_failures": 0,
        "daily_training_count": 0,
        "last_train_ts": 0.0,
        "today_restarts": {},
        "last_restart_ts": 0.0,
        "training_attempts": 0,
        "training_history": [],          # [{run_id, ts, base_model, metric_delta, vram_peak}]
        "flapping_history": {},          # {"gpu": ["ok", "down", "ok"]}
        "last_3_states": {},             # {"gpu": ["ok", "ok", "down"]}
        "goal_id": None,
        "goal_history": [],
        "date": None,
        # Spec29: evaluation timestamp for diagnose._check_unevaluated_ckpt,
        # prevents diagnose from always returning train after checkpoint completion
        # while evaluate never triggers.
        "last_evaluation_ts": 0.0,
        "last_evaluation_run_id": None,
        "last_evaluation_score": None,
        "last_evaluation_metric": None,
    }

    # H4 fix constants
    MAX_DAILY_TRAININGS = 5
    MIN_TRAIN_COOLDOWN_SECONDS = 2 * 3600  # 2 hours

    def __init__(self, path: str = None):
        """Initialize with default state. path defaults to ~/.forge/persistent_state.json."""
        self.path = path or os.path.expanduser("~/.forge/persistent_state.json")
        self.data = dict(self.DEFAULT)

    def load(self):
        """Load state from file. Uses defaults if file missing or corrupted."""
        if not os.path.exists(self.path):
            return
        try:
            with open(self.path, "r") as f:
                loaded = json.load(f)
            if isinstance(loaded, dict):
                self.data.update(loaded)
        except (json.JSONDecodeError, IOError, OSError):
            # H2 lesson: corrupted state must not crash the agent
            pass

        # Daily reset (PRD §4.3 state machine + H4 training count)
        today = datetime.now().strftime("%Y-%m-%d")
        if self.data.get("date") != today:
            self.data["today_restarts"] = {}
            self.data["daily_training_count"] = 0
            self.data["date"] = today

    def save(self):
        """Atomically write state back to file (H1 fix: .tmp + os.replace)."""
        try:
            os.makedirs(os.path.dirname(self.path), exist_ok=True)
            tmp = self.path + ".tmp"
            with open(tmp, "w") as f:
                json.dump(self.data, f, indent=2, ensure_ascii=False)
            os.replace(tmp, self.path)
        except Exception:
            # H1 + POSTMORTEM lesson: state write failure must not crash the loop
            if os.path.exists(self.path + ".tmp"):
                try:
                    os.remove(self.path + ".tmp")
                except OSError:
                    pass

    # ── Training gates (H4 fix) ──────────────────────────────

    def can_train(self) -> tuple[bool, str]:
        """Pre-training gate check: daily cap + minimum cooldown.

        Returns:
            (True, "ok") or (False, reason string)
        """
        count = self.data.get("daily_training_count", 0)
        if count >= self.MAX_DAILY_TRAININGS:
            return False, f"daily training limit reached ({count}/{self.MAX_DAILY_TRAININGS})"

        last_ts = self.data.get("last_train_ts", 0.0)
        elapsed = time.time() - last_ts
        if elapsed < self.MIN_TRAIN_COOLDOWN_SECONDS:
            remaining = self.MIN_TRAIN_COOLDOWN_SECONDS - elapsed
            return False, f"training cooldown not elapsed, wait {remaining/60:.0f} more minutes"

        return True, "ok"

    def record_train(self, run_id: str, metrics: dict = None):
        """Record one training run (increment daily_training_count + last_train_ts + training_history)."""
        self.load()
        self.data["daily_training_count"] = self.data.get("daily_training_count", 0) + 1
        self.data["last_train_ts"] = time.time()
        self.data["training_attempts"] = self.data.get("training_attempts", 0) + 1
        record = {
            "run_id": run_id,
            "ts": self.data["last_train_ts"],
            "metrics": metrics or {},
        }
        history = self.data.get("training_history", [])
        history.append(record)
        # Keep last 50 entries for oscillation detection (C3)
        self.data["training_history"] = history[-50:]
        self.save()

    # ── Flapping detection (C3 fix) ──────────────────────────────

    def is_flapping(self, key: str = "gpu") -> bool:
        """Detect whether a metric is oscillating between states.

        Pattern [down, up, down, up] -> True (flapping)
        Pattern [down, down, down]   -> False (sustained anomaly, not flapping)
        """
        states = self.data.get("last_3_states", {}).get(key, [])
        if len(states) < 3:
            return False
        if all(s == states[0] for s in states):
            return False
        for i in range(1, len(states)):
            if states[i] == states[i - 1]:
                return False
        return True

    def record_state(self, key: str, state: str):
        """Record the latest state of a metric (for flapping / oscillation detection)."""
        history = self.data.get("flapping_history", {}).get(key, [])
        history.append(state)
        if len(history) > 6:
            history = history[-6:]
        self.data.setdefault("flapping_history", {})[key] = history

        states = self.data.get("last_3_states", {}).get(key, [])
        states.append(state)
        if len(states) > 3:
            states = states[-3:]
        self.data.setdefault("last_3_states", {})[key] = states
        self.save()