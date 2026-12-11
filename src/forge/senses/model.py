"""
senses/model.py — model status probe (PRD §3.1)

P1 implemented:
  - HTTP GET http://localhost:11434/api/tags reads current Ollama models
  - checks LoRA adapter path (~/.forge/checkpoints/latest)
  - reads last 10 entries from ~/.forge/metrics.jsonl
"""

import json
import time
from collections import deque
from pathlib import Path
from typing import Dict, Any, List

import requests


def run_all() -> Dict[str, Any]:
    """Model status probe.

    Returns:
        {
            "available": bool,
            "production_model": None | str,
            "lora_adapter_path": None | str,
            "metric_history": [{"ts", "metric", "value"}],
            "error": None | str
        }
    """
    result: Dict[str, Any] = {
        "available": False,
        "production_model": None,
        "lora_adapter_path": None,
        "metric_history": [],
        "error": None,
    }

    # 1. Probe Ollama (retry 5s -> 15s, 2 attempts total, for cold-start tolerance)
    ollama_ok = False
    for attempt, timeout in enumerate((5, 15), start=1):
        try:
            resp = requests.get("http://localhost:11434/api/tags", timeout=timeout)
            resp.raise_for_status()
            payload = resp.json()
            models: List[Dict[str, str]] = payload.get("models", []) or []
            for m in models:
                name = m.get("name", "") or ""
                if name.lower().startswith("yingxin:"):
                    result["production_model"] = name
                    break
            ollama_ok = True
            break
        except Exception as exc:
            last_exc = exc
            if attempt < 2:
                time.sleep(0.5)
                continue
            # Ollama unavailable only records error, does not early-return — continue LoRA / metrics probe
            if not result["error"]:
                result["error"] = f"ollama: {last_exc}"

    # 2. LoRA adapter path (must be directory, file doesn't count)
    lora_path = Path.home() / ".forge" / "checkpoints" / "latest"
    try:
        if lora_path.is_dir():
            result["lora_adapter_path"] = str(lora_path)
    except Exception as exc:
        if not result["error"]:
            result["error"] = f"lora_path: {exc}"

    # 3. metric_history: take last 10 entries (streaming deque, avoid OOM)
    metrics_file = Path.home() / ".forge" / "metrics.jsonl"
    history: List[Dict[str, Any]] = []
    try:
        if metrics_file.is_file():
            tail: deque = deque(maxlen=10)
            with metrics_file.open("r", encoding="utf-8") as f:
                for raw in f:
                    tail.append(raw)
            for line in tail:
                line = line.strip()
                if not line:
                    continue
                try:
                    entry = json.loads(line)
                except json.JSONDecodeError:
                    continue
                history.append({
                    "ts": entry.get("ts"),
                    "metric": entry.get("metric"),
                    "value": entry.get("value"),
                })
            result["metric_history"] = history
    except Exception as exc:
        # File read failure does not crash, keep history empty
        # Only overwrite if error hasn't been set yet, avoid overwriting earlier Ollama error
        if not result["error"]:
            result["error"] = f"metrics.jsonl read failed: {exc}"

    # available: Ollama reachable = True (LoRA/metrics are auxiliary)
    result["available"] = ollama_ok
    return result


if __name__ == "__main__":
    import json
    print(json.dumps(run_all(), indent=2, ensure_ascii=False))