"""senses/gpu.py — GPU status probe (PRD §3.1)

Detects:
  - VRAM usage / available VRAM / total VRAM
  - Temperature / power / GPU utilization
  - GPU model / count

v4.0: added torch fallback (NVML driver mismatch scenarios)
"""

import subprocess
from typing import Dict, Any


def _run_nvidia_smi() -> Dict[str, Any]:
    """Read all GPUs via nvidia-smi."""
    result = {"ok": False, "gpus": [], "error": None}
    try:
        r = subprocess.run(
            ["nvidia-smi",
             "--query-gpu=index,name,temperature.gpu,utilization.gpu,memory.used,memory.total,memory.free,power.draw",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10,
        )
        if r.returncode != 0:
            result["error"] = (r.stderr or r.stdout or "nvidia-smi failed").strip()[-200:]
            return result

        gpus = []
        for line in r.stdout.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 8:
                continue
            try:
                gpus.append({
                    "index": int(parts[0]),
                    "name": parts[1],
                    "temp_c": int(parts[2]) if parts[2] else None,
                    "util_pct": int(parts[3]) if parts[3] else None,
                    "vram_used_mb": int(parts[4]) if parts[4] else None,
                    "vram_total_mb": int(parts[5]) if parts[5] else None,
                    "vram_free_mb": int(parts[6]) if parts[6] else None,
                    "power_w": float(parts[7]) if parts[7] else None,
                })
            except (ValueError, IndexError):
                continue
        result["ok"] = len(gpus) > 0
        result["gpus"] = gpus
        return result
    except FileNotFoundError:
        result["error"] = "nvidia-smi not found"
        return result
    except subprocess.TimeoutExpired:
        result["error"] = "nvidia-smi timeout"
        return result
    except Exception as e:
        result["error"] = str(e)
        return result


def _run_torch_fallback() -> Dict[str, Any]:
    """Fallback to torch when NVML fails."""
    try:
        import torch
        if not torch.cuda.is_available():
            return {"ok": False, "gpus": [], "error": "torch.cuda not available"}
        gpus = []
        for i in range(torch.cuda.device_count()):
            name = torch.cuda.get_device_name(i)
            total, free = torch.cuda.mem_get_info()
            gpus.append({
                "index": i,
                "name": name,
                "temp_c": None,  # torch cannot read
                "util_pct": None,  # torch cannot read
                "vram_used_mb": int((total - free) / 1024 / 1024),
                "vram_total_mb": int(total / 1024 / 1024),
                "vram_free_mb": int(free / 1024 / 1024),
                "power_w": None,
            })
        return {"ok": True, "gpus": gpus, "error": None}
    except Exception as e:
        return {"ok": False, "gpus": [], "error": f"torch fallback fail: {e}"}


def run_all() -> Dict[str, Any]:
    """P0 entry point."""
    raw = _run_nvidia_smi()
    if not raw["ok"] or not raw["gpus"]:
        # NVML failed -> fallback
        raw = _run_torch_fallback()
    if not raw["ok"] or not raw["gpus"]:
        return {
            "available": False, "count": 0, "primary": None,
            "vram_total_gb": 0.0, "vram_used_gb": 0.0, "vram_avail_gb": 0.0,
            "temp_c": None, "util_pct": None, "power_w": None,
            "raw": raw["gpus"], "error": raw["error"],
        }

    primary = raw["gpus"][0]
    return {
        "available": True,
        "count": len(raw["gpus"]),
        "primary": primary,
        "vram_total_gb": round(primary["vram_total_mb"] / 1024, 1) if primary["vram_total_mb"] else 0.0,
        "vram_used_gb": round(primary["vram_used_mb"] / 1024, 1) if primary["vram_used_mb"] else 0.0,
        "vram_avail_gb": round(primary["vram_free_mb"] / 1024, 1) if primary["vram_free_mb"] else 0.0,
        "temp_c": primary["temp_c"],
        "util_pct": primary["util_pct"],
        "power_w": primary["power_w"],
        "raw": raw["gpus"],
        "error": None,
    }


if __name__ == "__main__":
    import json
    print(json.dumps(run_all(), indent=2, ensure_ascii=False))