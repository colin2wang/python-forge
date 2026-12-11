"""
gates/vram.py — VRAM gate (PRD §3.7)

Available VRAM < recommended.estimated_vram_gb * vram_safe_ratio -> wait, retry next loop.

Design:
  - thin shell: delegates to skills/train._extract_recommended_vram_gb + _extract_vram_avail_gb
  - dual threshold: hard = upper bound (training peak, < this will OOM); soft = upper * vram_safe_ratio
  - fail-open: invalid input returns (True, "gate_disabled: <err>) does not block run_loop
  - default threshold_ratio read from ~/.forge/config/services.yaml: thresholds.vram_safe_ratio (1.2)
"""

from typing import Tuple, Dict, Any, Optional
import os


SERVICES_YAML = os.path.expanduser("~/.forge/config/services.yaml")
DEFAULT_VRAM_SAFE_RATIO = 1.2


def _load_vram_safe_ratio(path: str = SERVICES_YAML) -> float:
    """Read thresholds.vram_safe_ratio from services.yaml, fallback to default 1.2."""
    try:
        import yaml  # type: ignore
        if not os.path.isfile(path):
            return DEFAULT_VRAM_SAFE_RATIO
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        ratio = (data.get("thresholds") or {}).get("vram_safe_ratio")
        if ratio is None:
            return DEFAULT_VRAM_SAFE_RATIO
        r = float(ratio)
        return r if r > 0 else DEFAULT_VRAM_SAFE_RATIO
    except Exception:
        return DEFAULT_VRAM_SAFE_RATIO


def _extract_estimated_vram_gb(plan_recommended: Dict[str, Any]) -> Optional[float]:
    """Extract estimated_vram_gb (upper bound) from plan_recommended.

    Delegates to skills/train._extract_recommended_vram_gb (reuse range parsing "11-14").
    Fallback: independent simple extraction (single value / range string takes upper bound).
    """
    try:
        from forge.skills.train import _extract_recommended_vram_gb  # type: ignore
        upper, _ = _extract_recommended_vram_gb(plan_recommended or {})
        if upper is not None:
            return float(upper)
    except Exception:
        pass

    # Fallback: independent simple extraction
    try:
        rec = (plan_recommended or {}).get("recommended") or plan_recommended or {}
        val = rec.get("estimated_vram_gb")
        if val is None:
            return None
        if isinstance(val, (int, float)):
            return float(val)
        import re
        s = str(val)
        m = re.search(r"(\d+(?:\.\d+)?)\s*-\s*(\d+(?:\.\d+)?)", s)
        if m:
            return float(m.group(2))
        m = re.search(r"(\d+(?:\.\d+)?)", s)
        if m:
            return float(m.group(1))
    except Exception:
        return None
    return None


def _extract_vram_avail(gpu_info: Dict[str, Any]) -> Optional[float]:
    """Extract available VRAM (GB) from gpu_info. Delegates to skills/train._extract_vram_avail_gb."""
    try:
        from forge.skills.train import _extract_vram_avail_gb  # type: ignore
        # train.py helper expects status['gpu'] structure; try both entry points
        if isinstance(gpu_info, dict) and "vram_avail_gb" in gpu_info:
            v = _extract_vram_avail_gb({"gpu": gpu_info})
            if v is not None:
                return float(v)
        v = _extract_vram_avail_gb(gpu_info or {})
        if v is not None:
            return float(v)
    except Exception:
        pass

    # Fallback: read gpu_info top-level fields directly
    try:
        if not isinstance(gpu_info, dict):
            return None
        for k in ("vram_avail_gb", "vram_free_gb"):
            v = gpu_info.get(k)
            if v is not None:
                return float(v)
        gpu = gpu_info.get("gpu") or {}
        for k in ("vram_avail_gb", "vram_free_gb"):
            v = gpu.get(k)
            if v is not None:
                return float(v)
    except Exception:
        return None
    return None


def check(
    gpu_info: Dict[str, Any],
    plan_recommended: Dict[str, Any],
    threshold_ratio: Optional[float] = None,
) -> Tuple[bool, str]:
    """VRAM gate. Available VRAM >= estimated_vram_gb * vram_safe_ratio -> pass.

    Args:
        gpu_info: {'vram_avail_gb': float} or {'gpu': {...}}.
        plan_recommended: {'estimated_vram_gb': float | "11-14"}.
        threshold_ratio: default None -> read from services.yaml (1.2).

    Returns:
        (True, "ok") or (False, "vram_insufficient: ...") or
        (True, "gate_disabled: <err>") failure fallback (fail-open).

    Dual threshold:
        hard = upper (training peak). Below this -> hard block (will OOM).
        soft = upper * ratio. Between them -> soft warning, still pass.
        Note: this thin-shell contract only returns ok / insufficient. Soft warning is log-only.
    """
    try:
        if not isinstance(gpu_info, dict) or not isinstance(plan_recommended, dict):
            return True, "gate_disabled: invalid input types"

        if threshold_ratio is None:
            ratio = _load_vram_safe_ratio()
        else:
            try:
                r = float(threshold_ratio)
                ratio = r if r > 0 else _load_vram_safe_ratio()
            except (TypeError, ValueError):
                ratio = _load_vram_safe_ratio()

        avail = _extract_vram_avail(gpu_info)
        req = _extract_estimated_vram_gb(plan_recommended)

        if req is None:
            return True, "gate_disabled: cannot parse estimated_vram_gb"
        if avail is None:
            return True, "gate_disabled: cannot read vram_avail_gb"

        hard_threshold = req
        soft_threshold = req * ratio

        if avail < hard_threshold:
            # Hard block: below training peak -> will OOM
            return False, (
                f"vram_insufficient: need {soft_threshold:.1f}GB (hard {hard_threshold:.1f}GB), "
                f"have {avail:.1f}GB"
            )
        if avail < soft_threshold:
            # Soft warning: between peak and recommended — still pass (log only)
            import logging
            logging.getLogger(__name__).warning(
                f"VRAM headroom tight: available {avail:.1f}GB, "
                f"recommended >= {soft_threshold:.1f}GB (peak {hard_threshold:.1f}GB x {ratio})"
            )
        return True, "ok"
    except Exception as e:
        # fail-open: gate itself broken does not block loop
        return True, f"gate_disabled: {type(e).__name__}: {e}"