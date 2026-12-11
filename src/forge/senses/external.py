"""
senses/external.py — external change probe (PRD §3.1)

P0: placeholder (returns basic disk/memory view)
P1: detect
  - public crawl new data volume
  - simulation engine output volume
  - expert new annotation volume
  - disk/memory (reuse jianbing/system.py pattern)
"""

import subprocess
from typing import Dict, Any


def probe_disk(path: str = "/") -> Dict[str, Any]:
    """Probe disk usage at given path via df."""
    result = {"path": path, "total_gb": 0, "used_gb": 0, "pct": 0, "error": None}
    try:
        r = subprocess.run(["df", "-B1", path], capture_output=True, text=True, timeout=10)
        lines = r.stdout.strip().splitlines()
        if len(lines) >= 2:
            parts = lines[1].split()
            if len(parts) >= 5:
                total = int(parts[1])
                used = int(parts[2])
                result["total_gb"] = round(total / (1024 ** 3), 1)
                result["used_gb"] = round(used / (1024 ** 3), 1)
                result["pct"] = round(used / total * 100, 1) if total > 0 else 0
    except Exception as e:
        result["error"] = str(e)
    return result


def run_all() -> Dict[str, Any]:
    """P0: returns disk usage + data flywheel placeholder. P1 expands crawl pipeline counts."""
    disk = probe_disk()
    return {
        "available": disk.get("error") is None,
        "disk": disk,
        "crawl_new_count": 0,        # P1 placeholder
        "simulation_output_count": 0,  # P1 placeholder
        "expert_annotation_count": 0,  # P1 placeholder
        "error": disk.get("error"),
    }