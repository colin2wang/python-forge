"""
senses/training.py — training status probe (PRD §3.1)

P1 implemented:
  - scans PID file ~/.forge/training.pid (created when P3 training starts)
  - reads training log tail ~/.forge/logs/train.log
  - parses epoch / loss + computes loss_trend
"""

import os
import re
import subprocess
from typing import Dict, Any, Optional

PID_PATH = os.path.expanduser("~/.forge/training.pid")
LOG_PATH = os.path.expanduser("~/.forge/logs/train.log")

EPOCH_LOSS_RE = re.compile(
    r"epoch\s*[:\-=]?\s*(\d+(?:\.\d+)?).*?loss\s*[:\-=]?\s*([0-9]+(?:\.[0-9]+)?)",
    re.IGNORECASE,
)
EPOCH_RE = re.compile(r"epoch\s*[:\-=]?\s*(\d+(?:\.\d+)?)", re.IGNORECASE)
LOSS_RE = re.compile(r"loss\s*[:\-=]?\s*([0-9]+(?:\.[0-9]+)?)", re.IGNORECASE)


def _clear_pid_file(path: str) -> None:
    """Atomically clear PID file to empty string."""
    try:
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            f.write("")
        os.replace(tmp, path)
    except Exception:
        pass


def _pid_alive(pid: int) -> bool:
    """Check if a process is alive via `ps -p <pid>`. Returns False on failure."""
    try:
        r = subprocess.run(["ps", "-p", str(pid)], capture_output=True, timeout=5)
        return r.returncode == 0
    except Exception:
        return False


def _read_pid(path: str) -> Optional[int]:
    """Read first non-empty, non-comment token from PID file. Returns None on failure."""
    if not os.path.isfile(path):
        return None
    raw = ""
    try:
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                candidate = line.strip()
                if not candidate or candidate.startswith("#"):
                    continue
                raw = candidate
                break
        if not raw:
            return None
        token = raw.split()[0]
        return int(token)
    except (ValueError, OSError) as e:
        import warnings
        warnings.warn(f"_read_pid: cannot parse pid from {path!r} ({raw!r}): {e}")
        return None


def _read_tail(path: str, max_bytes: int = 4096) -> str:
    """Stream the tail of a (potentially large) log file without loading it whole.

    Uses seek + read(-N) to grab only the last ~4KB, so 100MB logs do not OOM.
    Falls back gracefully for empty / tiny files.
    """
    with open(path, "rb") as fb:
        fb.seek(0, os.SEEK_END)
        size = fb.tell()
        if size == 0:
            return ""
        fb.seek(max(0, size - max_bytes), os.SEEK_SET)
        chunk = fb.read().decode("utf-8", errors="replace")
    # Drop a partial first line if we didn't start at offset 0.
    if size > max_bytes:
        nl = chunk.find("\n")
        if nl != -1:
            chunk = chunk[nl + 1 :]
    return chunk


def _parse_log(path: str) -> Dict[str, Any]:
    """Parse training log to extract epoch, loss, and loss trend."""
    if not os.path.isfile(path):
        return {"current_epoch": None, "current_loss": None, "loss_trend": "unknown"}

    try:
        text = _read_tail(path)
    except Exception:
        return {"current_epoch": None, "current_loss": None, "loss_trend": "unknown"}

    lines = text.splitlines()

    current_epoch: Optional[float] = None
    current_loss: Optional[float] = None
    loss_values: List[float] = []
    epoch_values: List[float] = []  # for distinct-epoch count

    last_seen_epoch: Optional[float] = None

    for line in lines:
        m = EPOCH_LOSS_RE.search(line)
        if m:
            try:
                ep = float(m.group(1))
                lv = float(m.group(2))
            except ValueError:
                continue
            current_epoch = ep
            current_loss = lv
            loss_values.append(lv)
            epoch_values.append(ep)
            last_seen_epoch = ep
            continue
        em = EPOCH_RE.search(line)
        if em:
            try:
                ep = float(em.group(1))
            except ValueError:
                continue
            current_epoch = ep
            last_seen_epoch = ep
            continue
        lm = LOSS_RE.search(line)
        if lm and last_seen_epoch is not None:
            try:
                lv = float(lm.group(1))
            except ValueError:
                continue
            current_loss = lv
            loss_values.append(lv)
            epoch_values.append(last_seen_epoch)

    # loss_trend: take loss from last 5 distinct epochs, compare first vs last
    trend = "unknown"
    seen_epochs: Dict[float, float] = {}
    for ep, lv in zip(epoch_values, loss_values):
        seen_epochs[ep] = lv  # later occurrences overwrite -> "latest loss per epoch"
    distinct_epochs = sorted(seen_epochs.keys())
    if len(distinct_epochs) >= 2:
        ordered = [seen_epochs[e] for e in distinct_epochs[-5:]]
        first, last = ordered[0], ordered[-1]
        eps = max(abs(first), abs(last), 1e-6) * 1e-3
        if last < first - eps:
            trend = "decreasing"
        elif last > first + eps:
            trend = "increasing"
        else:
            trend = "plateau"

    return {
        "current_epoch": int(current_epoch) if current_epoch is not None else None,
        "current_loss": current_loss,
        "loss_trend": trend,
    }


def run_all() -> Dict[str, Any]:
    """Training status probe.

    Returns:
        {
            "available": bool,
            "active_pid": None | int,
            "current_epoch": None | int,
            "current_loss": None | float,
            "loss_trend": "unknown" | "decreasing" | "increasing" | "plateau",
            "error": None | str
        }
    """
    result: Dict[str, Any] = {
        "available": True,
        "active_pid": None,
        "current_epoch": None,
        "current_loss": None,
        "loss_trend": "unknown",
        "error": None,
    }

    try:
        # 1. PID handling
        pid = _read_pid(PID_PATH)
        if pid is not None:
            if _pid_alive(pid):
                result["active_pid"] = pid
            else:
                _clear_pid_file(PID_PATH)

        # 2. Log parsing
        log_info = _parse_log(LOG_PATH)
        result["current_epoch"] = log_info["current_epoch"]
        result["current_loss"] = log_info["current_loss"]
        result["loss_trend"] = log_info["loss_trend"]
    except Exception as e:
        return {
            "available": False,
            "active_pid": None,
            "current_epoch": None,
            "current_loss": None,
            "loss_trend": "unknown",
            "error": str(e),
        }

    return result


if __name__ == "__main__":
    import json
    print(json.dumps(run_all(), indent=2, ensure_ascii=False))