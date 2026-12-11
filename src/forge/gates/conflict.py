"""
gates/conflict.py — training conflict gate (PRD §3.7)

Training already running -> wait for it to complete.

Design:
  - thin shell, delegates to skills/train._check_pid_conflict for implementation
  - prefers senses/training.run_all() probe output (active_pid) to avoid redundant ps
  - fallback: read ~/.forge/training.pid (PID_PATH) via train.py helper
  - fail-open: exception / check failure -> (True, "gate_disabled: <err>) does not block run_loop
"""

from typing import Tuple, Dict, Any
import os
import subprocess


PID_PATH = os.path.expanduser("~/.forge/training.pid")


def _pid_alive(pid: int) -> bool:
    """Check if a process is alive via `ps -p <pid>`. Returns False on failure."""
    try:
        r = subprocess.run(["ps", "-p", str(pid)], capture_output=True, timeout=5)
        return r.returncode == 0
    except Exception:
        return False


def _read_pid_file(path: str = PID_PATH):
    """Read first non-empty token from PID file. Returns None on failure."""
    if not os.path.isfile(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                candidate = line.strip()
                if not candidate or candidate.startswith("#"):
                    continue
                token = candidate.split()[0]
                try:
                    return int(token)
                except ValueError:
                    return None
    except (OSError, IOError):
        return None
    return None


def check(senses_training_status: Dict[str, Any]) -> Tuple[bool, str]:
    """Training conflict gate. senses_training_status: {'active_pid': int | None, ...}.

    Decision matrix:
      - active_pid is not None and ps alive  -> (False, "training_already_running: pid=<pid>")
      - active_pid is not None but ps dead   -> (True,  "stale_pid_cleanup_needed")
      - active_pid is None                   -> (True,  "no_conflict") (uses PID_PATH fallback)
      - exception                             -> (True,  "gate_disabled: <err>") fail-open

    Returns:
        (True, reason) or (False, "training_already_running: pid=<pid>")
    """
    try:
        if not isinstance(senses_training_status, dict):
            senses_training_status = {}

        # 1. Prefer active_pid from senses/training probe
        active_pid = senses_training_status.get("active_pid")

        if active_pid is not None:
            try:
                pid_int = int(active_pid)
            except (TypeError, ValueError):
                return True, f"gate_disabled: invalid active_pid type {type(active_pid).__name__}"

            if _pid_alive(pid_int):
                return False, f"training_already_running: pid={pid_int}"
            # Probe reported a PID but ps says it's dead -> zombie, needs cleanup
            return True, "stale_pid_cleanup_needed"

        # 2. Fallback: read PID_PATH directly (probe not run / unavailable)
        fallback_pid = _read_pid_file()
        if fallback_pid is None:
            return True, "no_conflict"
        if _pid_alive(fallback_pid):
            return False, f"training_already_running: pid={fallback_pid} (from PID_PATH)"
        # Stale PID file, let caller clean up
        return True, "no_active_pid"

    except Exception as e:
        # fail-open: gate itself broken should not block run_loop
        return True, f"gate_disabled: {type(e).__name__}: {e}"