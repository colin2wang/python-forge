"""
think/gpu_advisor.py — GPU adaptive engine (core innovation)

Input GPU + Goal + data volume -> training config recommendation.
Reads config/gpu_profiles.yaml, gives base_model / quant / lora_r / batch / etc. recommendations
based on local GPU.

Core innovation: automatically adapt training config for different GPU / data volumes; no manual lookup needed.
Cross-validates with community-verified VRAM estimation table, warns when deviation exceeds threshold.

Output schema (stable contract):
    {
        "feasible_models": [str],
        "recommended": {
            "base_model", "quantization",
            "lora_r", "alpha",
            "batch_size", "grad_accum", "max_len",
            "estimated_vram_gb":  # string, e.g. "11-14" (range)
            "estimated_time_hr", "risk_level",
        },
        "alternatives": [{...}],
        "warnings": [str],
        "_profile_used": str,
    }
"""
from __future__ import annotations

import os
import re
import sys
from typing import Any, Dict, List, Optional

try:
    import yaml  # type: ignore
except ImportError:  # pragma: no cover - fallback only in environments without PyYAML
    yaml = None  # type: ignore


_PROFILES_PATH = os.path.expanduser("~/.forge/config/gpu_profiles.yaml")

# Local default (current deployment: RTX 5060 Ti 16GB)
_DEFAULT_PROFILE_KEY = "rtx_5060ti_16gb"


# ----------------------------------------------------------------------
# load_profiles
# ----------------------------------------------------------------------
def load_profiles() -> Dict[str, Any]:
    """Read ~/.forge/config/gpu_profiles.yaml, return structured dict.

    Returns:
        {
            "profiles": {
                "rtx_5060ti_16gb": {"name", "vram_gb", "sm", "recommended", "warnings"},
                ...
            },
            "verified_vram_estimates": {...},
            "default_profile": "rtx_5060ti_16gb"
        }

    Any missing field returns empty list/dict; yaml file not found / parse failure returns empty structure (no raise).
    """
    empty: Dict[str, Any] = {
        "profiles": {},
        "verified_vram_estimates": {},
        "default_profile": _DEFAULT_PROFILE_KEY,
    }

    if yaml is None:
        print("[gpu_advisor] PyYAML missing; load_profiles returning empty",
              file=sys.stderr)
        return empty

    if not os.path.exists(_PROFILES_PATH):
        print(f"[gpu_advisor] profiles yaml not found: {_PROFILES_PATH}",
              file=sys.stderr)
        return empty

    try:
        with open(_PROFILES_PATH, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
    except (OSError, yaml.YAMLError) as e:  # type: ignore[attr-defined]
        print(f"[gpu_advisor] yaml parse error: {e}", file=sys.stderr)
        return empty

    profiles_raw = raw.get("profiles") or {}
    profiles: Dict[str, Dict[str, Any]] = {}
    for key, val in profiles_raw.items():
        if not isinstance(val, dict):
            continue
        profiles[str(key)] = {
            "name": str(val.get("name", key)),
            "vram_gb": val.get("vram_gb"),
            "sm": str(val.get("sm", "")),
            "recommended": list(val.get("recommended") or []),
            "warnings": list(val.get("warnings") or []),
            "notes": str(val.get("notes", "")),
        }

    verified = raw.get("verified_vram_estimates") or {}
    if not isinstance(verified, dict):
        verified = {}

    return {
        "profiles": profiles,
        "verified_vram_estimates": verified,
        "default_profile": _DEFAULT_PROFILE_KEY,
    }


# ----------------------------------------------------------------------
# Internal helpers
# ----------------------------------------------------------------------
def _match_profile_key(gpu_info: Dict[str, Any],
                       profiles: Dict[str, Dict[str, Any]]) -> Optional[str]:
    """Match profile key by gpu_info.primary.name (substring / case-insensitive)."""
    primary = (gpu_info or {}).get("primary") or {}
    name = (primary.get("name") or "").strip()
    if not name:
        return None

    name_low = name.lower()
    # Bidirectional substring matching: prof_name may be shorter in GPU report ("Tesla V100" vs "NVIDIA Tesla V100")
    candidates = sorted(
        profiles.items(),
        key=lambda kv: len(kv[1].get("name", "")),
        reverse=True,
    )
    for key, prof in candidates:
        prof_name = (prof.get("name") or "").lower()
        if not prof_name:
            continue
        if prof_name in name_low or name_low in prof_name:
            return key
    return None


def _parse_time_hr(est: Any) -> str:
    """Parse yaml estimated_time like '8-12 hours' -> arithmetic mean (str, keep integer)."""
    if not isinstance(est, str):
        return ""
    m = re.search(r"(\d+(?:\.\d+)?)\s*-\s*(\d+(?:\.\d+)?)", est)
    if not m:
        return est
    try:
        lo, hi = float(m.group(1)), float(m.group(2))
        avg = (lo + hi) / 2.0
        if avg.is_integer():
            return str(int(avg))
        return f"{avg:.1f}"
    except ValueError:
        return est


def _recommended_fields(rec: Dict[str, Any], data_size: int) -> Dict[str, Any]:
    """Convert a yaml recommended entry to contract schema."""
    lora_r = int(rec.get("max_lora_r", 32))
    # In actual training r cannot directly take max — leave headroom; but this interface
    # only outputs yaml recommended values, trainer clamps on its own; keep consistent here, record raw.
    batch = int(rec.get("max_batch", 1))
    accum = int(rec.get("max_grad_accum", 1))
    seq_len = int(rec.get("max_seq_len", 1024))

    # data_size affects grad_accum experience value: less data -> more accumulation to maintain effective batch
    # Only give hint, don't force change value.
    if data_size and data_size < 500 and accum < 4:
        accum = 4  # small dataset forces minimum accumulation

    # VRAM estimate scales with seq_len: yaml measured values based on seq=1024, seq doubling approx linear VRAM growth
    _est_raw = str(rec.get("estimated_vram_gb", ""))
    _em = re.search(r"(\d+(?:\.\d+)?)\s*-\s*(\d+(?:\.\d+)?)", _est_raw)
    _est_scaled = _est_raw
    if _em and seq_len and seq_len != 1024:
        _lo, _hi = float(_em.group(1)), float(_em.group(2))
        _factor = 0.4 + 0.6 * (seq_len / 1024.0)  # weights 40% fixed + activations 60% linear with seq
        _est_scaled = f"{_lo * _factor:.0f}-{_hi * _factor:.0f}"

    return {
        "base_model": str(rec.get("base_model", "")),
        "quantization": str(rec.get("quantization", "")),
        "lora_r": lora_r,
        "alpha": lora_r * 2,
        "batch_size": batch,
        "grad_accum": accum,
        "max_len": seq_len,
        "estimated_vram_gb": _est_scaled,
        "estimated_time_hr": _parse_time_hr(rec.get("estimated_time", "")),
        "risk_level": str(rec.get("risk_level", "medium")),
        "notes": str(rec.get("notes", "")),
    }


def _parse_size_family(base_model: str) -> Optional[str]:
    """Extract size family from base_model, e.g. 'Qwen3-8B-Instruct' -> '8B'.

    Matches -<digits><B|M>- (B=Billion, M=Million); returns None if not found.
    """
    if not base_model:
        return None
    m = re.search(r"[-_](\d+(?:\.\d+)?)\s*([BMK])\b", base_model, re.IGNORECASE)
    if not m:
        return None
    return f"{m.group(1).rstrip('.0')}{m.group(2).upper()}"


def _parse_quant(base_model: str, rec: Dict[str, Any]) -> str:
    """Detect QLoRA / LoRA / full from base_model + quantization field."""
    q = str(rec.get("quantization", "")).lower()
    bm = base_model.lower()
    if "qlora" in q or "4bit" in q or "4-bit" in q or "bnb" in q:
        return "qlora"
    if "lora" in q or "8bit" in q:
        return "lora"
    if "qlora" in bm or "4bit" in bm:
        return "qlora"
    if "lora" in bm:
        return "lora"
    return "full"


def _verified_lookup(rec: Dict[str, Any],
                     verified: Dict[str, Any]) -> Optional[Any]:
    """Structurally look up verified_vram_estimates table by (size_family, quant).

    verified key format: 'Qwen3-8B QLoRA r=32 bsz=2 seq=2048'.
    Returns matching entry's (key, value); returns None if not found.
    """
    if not verified or not isinstance(verified, dict):
        return None

    base = str(rec.get("base_model", ""))
    quant = _parse_quant(base, rec)
    family = _parse_size_family(base)

    # Fallback: get brand prefix from base_model (e.g. 'Qwen3-8B-Instruct' -> 'Qwen3')
    brand = base.split("-")[0] if base else ""

    best: Optional[Any] = None
    best_score = -1

    for vkey, vval in verified.items():
        vkey_str = str(vkey)
        vkey_low = vkey_str.lower()
        score = 0
        # Brand prefix: 'Qwen3-8B QLoRA ...' contains 'Qwen3'
        if brand and brand.lower() in vkey_low:
            score += 2
        # Size family: '8B' must appear
        if family and re.search(rf"\b{re.escape(family)}\b", vkey_str, re.IGNORECASE):
            score += 4
        # Quant flag
        if quant == "qlora" and "qlora" in vkey_low:
            score += 3
        elif quant == "lora" and ("lora" in vkey_low) and ("qlora" not in vkey_low):
            score += 2
        elif quant == "full" and ("full" in vkey_low or "fp16" in vkey_low or "bf16" in vkey_low):
            score += 2

        # At least brand + size must both match to be a candidate
        if score >= 6 and score > best_score:
            best_score = score
            best = (vkey, vval)

    return best


def _vram_check(profile_key: str,
                rec: Dict[str, Any],
                verified: Dict[str, Any],
                vram_avail_gb: Optional[float],
                warnings: List[str]) -> None:
    """Cross-validate VRAM estimate (structural matching).

    Deviation > 3GB warning; estimated upper bound > vram_avail_gb must warning.
    """
    if vram_avail_gb is None or vram_avail_gb <= 0:
        return

    # Take estimated_vram_gb upper bound (e.g. "11-14" -> 14)
    est = str(rec.get("estimated_vram_gb", ""))
    m = re.search(r"(\d+(?:\.\d+)?)\s*-\s*(\d+(?:\.\d+)?)", est)
    if not m:
        return
    hi = float(m.group(2))

    # 1) Cross-compare with verified table
    hit = _verified_lookup(rec, verified)
    if hit is not None:
        vkey, vram_range = hit
        vm = re.search(r"(\d+(?:\.\d+)?)\s*-\s*(\d+(?:\.\d+)?)", str(vram_range))
        if vm:
            v_hi = float(vm.group(2))
            if abs(hi - v_hi) > 3.0:
                warnings.append(
                    f"[{profile_key}] VRAM estimate deviation from verified table: "
                    f"yaml={est}GB, verified({vkey})={vram_range}GB"
                )

    # 2) Compare with local available VRAM
    if hi > vram_avail_gb:
        warnings.append(
            f"VRAM risk: config estimate {est}GB exceeds available {vram_avail_gb:.1f}GB "
            f"— recommend reducing batch or max_seq_len"
        )


# ----------------------------------------------------------------------
# recommend_training_config
# ----------------------------------------------------------------------
def recommend_training_config(
    gpu_info: Dict[str, Any],
    goal: Dict[str, Any],
    data_size: int,
) -> Dict[str, Any]:
    """GPU adaptive engine (core innovation).

    Args:
        gpu_info: senses.gpu.run_all() output, contains (count, vram_total_gb, vram_avail_gb, primary.name)
        goal: goals/<id>.yaml parsed dict, contains targets + training
        data_size: training data count (int)

    Returns:
        See module docstring schema.

    Top-level try/except: any unexpected exception doesn't crash, returns degraded result
    with `warnings: ["advisor_crashed: ..."]`, caller can still continue.
    """
    try:
        return _recommend_training_config_impl(gpu_info, goal, data_size)
    except Exception as e:  # noqa: BLE001 - top-level fallback
        print(f"[gpu_advisor] recommend_training_config crashed: "
              f"{type(e).__name__}: {e}", file=sys.stderr)
        return {
            "feasible_models": [],
            "recommended": {},
            "alternatives": [],
            "warnings": [f"advisor_crashed: {type(e).__name__}: {e}"],
            "_profile_used": "",
        }


def _recommend_training_config_impl(
    gpu_info: Dict[str, Any],
    goal: Dict[str, Any],
    data_size: int,
) -> Dict[str, Any]:
    """Actual implementation of recommend_training_config (wrapped by top-level try/except)."""
    profiles_dict = load_profiles()
    profiles = profiles_dict.get("profiles") or {}
    verified = profiles_dict.get("verified_vram_estimates") or {}
    default_key = profiles_dict.get("default_profile") or _DEFAULT_PROFILE_KEY

    warnings: List[str] = []

    # 1. Profile matching
    profile_key = _match_profile_key(gpu_info or {}, profiles) or default_key
    profile = profiles.get(profile_key)
    if profile is None:
        warnings.append(f"profile_missing_in_yaml: '{profile_key}' not found, "
                        f"falling back to default '{default_key}'")
        profile_key = default_key
        profile = profiles.get(profile_key, {"recommended": [], "warnings": []})
    if not profiles:
        warnings.append("gpu_profiles_yaml_unavailable: "
                        "no profiles loaded; advisor using empty defaults")

    rec_list = list(profile.get("recommended") or [])
    warnings.extend(profile.get("warnings") or [])

    # 2. Goal training preference — if preferred_model specified and in rec_list, promote to first
    preferred_model = ""
    try:
        preferred_model = str((goal or {}).get("training", {}).get("preferred_model", ""))
    except Exception:
        preferred_model = ""

    if preferred_model:
        promoted = [r for r in rec_list
                    if isinstance(r, dict) and r.get("base_model") == preferred_model]
        rest = [r for r in rec_list
                if isinstance(r, dict) and r.get("base_model") != preferred_model]
        rec_list = promoted + rest

    # 3. Main recommendation + alternatives
    feasible_models: List[str] = [
        str(r.get("base_model", "")) for r in rec_list if isinstance(r, dict)
    ]

    recommended: Dict[str, Any] = {}
    alternatives: List[Dict[str, Any]] = []

    if rec_list and isinstance(rec_list[0], dict):
        recommended = _recommended_fields(rec_list[0], data_size or 0)
        for r in rec_list[1:]:
            if isinstance(r, dict):
                alternatives.append(_recommended_fields(r, data_size or 0))
    else:
        warnings.append(f"profile '{profile_key}' has no recommended entries")

    # 4. Verified VRAM cross-validation
    vram_avail = None
    try:
        v = (gpu_info or {}).get("vram_avail_gb")
        if v is not None:
            vram_avail = float(v)
    except (TypeError, ValueError):
        vram_avail = None

    if recommended:
        _vram_check(profile_key, recommended, verified, vram_avail, warnings)
        # Auto-reduce max_seq_len by half when estimated upper bound exceeds GPU capacity
        # (activation VRAM approx linear with seq, seq halved total VRAM approx 0.7x),
        # loop until fits GPU or reaches lower bound 512
        _est = str(recommended.get("estimated_vram_gb", ""))
        _em = re.search(r"(\d+(?:\.\d+)?)\s*-\s*(\d+(?:\.\d+)?)", _est)
        _seq = int(recommended.get("max_len", 1024))
        if _em and vram_avail and vram_avail > 0:
            _hi = float(_em.group(2))
            while _hi > vram_avail and _seq > 512:
                _seq = _seq // 2
                _hi = _hi * 0.7  # seq halved, total VRAM approx 30% reduction (weights 40% fixed + activations 60% halved)
                _est_new = f"{int(_hi * 0.8)}-{int(_hi)}"
                recommended["max_len"] = _seq
                recommended["estimated_vram_gb"] = _est_new
                warnings.append(
                    f"VRAM exceeds capacity, auto-reduce max_seq_len -> {_seq} (estimate {_est_new}GB <= available {vram_avail:.1f}GB)"
                )

    # 5. data_size sanity
    if not data_size or data_size <= 0:
        warnings.append("data_size <= 0; recommendation is only a default starting point, actual data needed")

    return {
        "feasible_models": feasible_models,
        "recommended": recommended,
        "alternatives": alternatives,
        "warnings": warnings,
        "_profile_used": profile_key,
    }


# ----------------------------------------------------------------------
# CLI smoke (allows direct python -m think.gpu_advisor self-check)
# ----------------------------------------------------------------------
if __name__ == "__main__":  # pragma: no cover
    p = load_profiles()
    print("profiles keys:", list(p.get("profiles", {}).keys()))
    # GPU name dynamically read from gpu_profiles.yaml (machine-difference configuration)
    _default_gpu_name = next(
        (prof.get("name", "unknown") for prof in p.get("profiles", {}).values()
         if prof.get("name")),
        "unknown",
    )
    fake_gpu = {
        "primary": {"name": _default_gpu_name},
        "vram_total_gb": 15.9,
        "vram_avail_gb": 15.3,
    }
    fake_goal = {
        "targets": {"sfbt_compliance": {"target": 0.5, "weight": 0.5}},
        "training": {"preferred_model": "Qwen3-8B-Instruct"},
    }
    r = recommend_training_config(fake_gpu, fake_goal, 15000)
    print("recommended:", r["recommended"])
    print("warnings:", r["warnings"])

    # ---- error-path assertions (not just testing happy path) ----
    # 1) Empty gpu_info + empty goal -> don't crash, return degraded shape
    r_empty = recommend_training_config({}, {}, 0)
    assert "feasible_models" in r_empty and "warnings" in r_empty, \
        f"empty input must return schema, got {r_empty}"
    assert any("data_size <= 0" in w for w in r_empty["warnings"]), \
        f"data_size=0 must warn, got {r_empty['warnings']}"

    # 2) Unknown GPU (no profile match) -> use default profile, don't crash
    r_unknown = recommend_training_config(
        {"primary": {"name": "Imaginary-GPU-XYZ-9000"}}, {}, 100,
    )
    assert r_unknown["_profile_used"], \
        f"unknown GPU must fall back to default, got {r_unknown}"

    # 3) Top-level exception fallback: inject input that triggers internal error
    #    (non-dict mixed in rec_list) — don't crash, should return advisor_crashed
    class _Boom:
        def get(self, k, default=None):
            if k == "primary":
                raise RuntimeError("simulated gpu probe failure")
            return default

    r_crash = recommend_training_config(_Boom(), {}, 10)  # type: ignore[arg-type]
    assert any("advisor_crashed" in w for w in r_crash["warnings"]), \
        f"crash must surface as advisor_crashed warning, got {r_crash}"

    print("[gpu_advisor] smoke + 3 error-path assertions: OK")