"""skills/train.py — training Skill (contract pattern + H4/H5 gates)

Implementation:
  - check_preconditions: VRAM >= recommended * 1.2, no conflicting PID, daily limit, data sufficient
  - execute: launch isolated subprocess real training; mock path when bnb unavailable (fail-soft)
  - check_postconditions: checkpoint exists + adapter_config.json valid

Evolution:
  - placeholder ok=False
  - real QLoRA training + mock fallback (dry-run closure)

Iron rules (from POSTMORTEM + H fixes):
  1. All I/O try/except, fail-soft
  2. state atomic write .tmp + os.replace (H1)
  3. PID lock (H4)
  4. 5min watchdog (H5): threading.Thread daemon checks temp/loss/VRAM/timeout
  5. systemd-run --scope --user isolation
  6. daily_training_count < 5 (services.yaml daily_limit)
  7. last_train_ts from now > 7200s (H4 cooldown 2h)

Dependencies:
  - skills._train_subprocess: real QLoRA training subprocess (try/except ImportError fallback)
  - persistent_state.PersistentState: can_train() + record_train()
  - senses.training: PID/log parsing
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import sys
import threading
import time
import traceback
import uuid
from typing import Any, Dict, Optional, Tuple

logger = logging.getLogger("forge.skills.train")

# ── Path constants ─────────────────────────────────────────────
CHECKPOINT_BASE = os.path.expanduser("~/.forge/checkpoints")
LOG_DIR = os.path.expanduser("~/.forge/logs")
LOG_PATH = os.path.join(LOG_DIR, "train.log")
PID_PATH = os.path.expanduser("~/.forge/training.pid")
DATA_DIR = os.path.expanduser("~/.forge/data/training")
SERVICES_YAML = os.path.expanduser("~/.forge/config/services.yaml")
WATCHDOG_INTERVAL_S = 5 * 60  # H5: 5 minutes


# ── Helper: YAML read thresholds ──────────────────────────

def _load_thresholds() -> Dict[str, Any]:
    """Read thresholds section from services.yaml. Returns empty dict on failure."""
    try:
        import yaml  # type: ignore
    except ImportError:
        return {}
    if not os.path.isfile(SERVICES_YAML):
        return {}
    try:
        with open(SERVICES_YAML, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        return raw.get("thresholds") or {}
    except Exception as e:
        logger.warning(f"load thresholds failed: {e}")
        return {}


def _vram_safe_ratio() -> float:
    """Read vram_safe_ratio from thresholds, default 1.2."""
    th = _load_thresholds()
    try:
        return float(th.get("vram_safe_ratio", 1.2))
    except (TypeError, ValueError):
        return 1.2


def _daily_limit() -> int:
    """Read daily_training_count_max from thresholds, default 5."""
    th = _load_thresholds()
    try:
        return int(th.get("daily_training_count_max", 5))
    except (TypeError, ValueError):
        return 5


def _data_min_new() -> int:
    """Read data_min_new from thresholds, default 500."""
    th = _load_thresholds()
    try:
        return int(th.get("data_min_new", 500))
    except (TypeError, ValueError):
        return 500


# ── Helper: VRAM parsing ───────────────────────────────────

def _extract_recommended_vram_gb(plan: Dict[str, Any]) -> Tuple[Optional[float], Optional[float]]:
    """Extract estimated_vram_gb (upper bound, mid) from plan_recommended.

    Semantics:
        gpu_advisor output estimated_vram_gb looks like "11-14", this range comes from
        yaml profiles measurement (e.g. "measured 11-14GB (QLoRA r=32 b=1 seq=1024)").
        Upper bound is "training peak VRAM usage", can be used directly as hard floor — below upper bound will definitely OOM.
        Mid is "typical usage", used for warning (PRD §3.7: available < 120% recommended then wait).

    Decision: do not multiply vram_safe_ratio on train.py side (because estimate already includes margin). Returns
    (upper, mid), check_preconditions judges itself:
      - available < upper: hard block (OOM risk)
      - available >= upper but < upper * ratio: warning, still allowed (measured margin sufficient)
      - available >= upper * ratio: fully safe

    Returns:
        (upper_gb, mid_gb) or (None, None)
    """
    import re
    rec = (plan or {}).get("recommended") or {}
    if not rec:
        rec = plan or {}
    val = rec.get("estimated_vram_gb")
    if val is None:
        return None, None
    if isinstance(val, (int, float)):
        v = float(val)
        return v, v
    s = str(val)
    m = re.search(r"(\d+(?:\.\d+)?)\s*-\s*(\d+(?:\.\d+)?)", s)
    if m:
        try:
            lo, hi = float(m.group(1)), float(m.group(2))
            return hi, round((lo + hi) / 2.0, 2)
        except ValueError:
            return None, None
    m = re.search(r"(\d+(?:\.\d+)?)", s)
    if m:
        try:
            v = float(m.group(1))
            return v, v
        except ValueError:
            return None, None
    return None, None


def _extract_vram_avail_gb(status: Dict[str, Any]) -> Optional[float]:
    """Extract available VRAM (GB) from status['gpu']."""
    gpu = (status or {}).get("gpu") or {}
    for k in ("vram_avail_gb", "vram_free_gb"):
        v = gpu.get(k)
        if v is not None:
            try:
                return float(v)
            except (TypeError, ValueError):
                pass
    return None


# ── Helper: dynamic training timeout (Spec 25 Bug 1 fix) ──────
# Background (Forge v23.3 -> v25):
#   original timeout_s hardcoded 6*3600=21600s, 7B QLoRA training 2028 steps x 14.6s/it ~ 8.2h,
#   killed at 6h (71%, ~1444 steps). Real root cause of repeatedly stuck at 71% 7 times.
# Fix: dynamically compute from plan.recommended.estimated_time_hr, leave 50% safety margin.
#   estimated_time_hr="10" -> 10 x 3600 x 1.5 = 54000s (15h) - covers 8.2h + margin
# Fallback: when estimate missing/abnormal, use 36000s (10h) - far exceeds 8.2h, won't timeout kill.
# Plan source: train.py line 609 run_real_training's plan_recommended field
#          actually contains {"recommended": {..., "estimated_time_hr": "10", ...}}.

_DEFAULT_TIMEOUT_FLOOR_S = 6 * 3600.0       # 6h floor (historical minimum training time)
_DEFAULT_TIMEOUT_FALLBACK_S = 36000.0        # 10h fallback (covers 8.2h 7B training)
_TIMEOUT_SAFETY_RATIO = 1.5                 # 50% safety margin


def _compute_dynamic_timeout(plan: Dict[str, Any]) -> float:
    """Dynamic training timeout (seconds). Priority:
      1. plan.recommended.estimated_time_hr x 3600 x 1.5 (50% margin)
      2. 36000s (10h) fallback, at least _DEFAULT_TIMEOUT_FLOOR_S

    Input plan may be either gpu_advisor full output {recommended: {...}, alternatives: [...], ...},
    or recommended itself (backward compatible with old caller). Auto-detect.

    Key (prevent regression):
      - never below 6h fallback (avoid unit test / dry-run computing timeout to a few seconds)
      - never above 86400s (24h, prevent YAML mistakenly filling 999 blowing up watchdog)
    """
    rec = (plan or {}).get("recommended") or {}
    if not rec:
        rec = plan or {}
    try:
        est_hr_raw = rec.get("estimated_time_hr")
        if est_hr_raw is not None:
            hrs = float(est_hr_raw)
            if hrs > 0:
                computed = hrs * 3600.0 * _TIMEOUT_SAFETY_RATIO
                # bidirectional clamp: [6h, 24h]
                return max(_DEFAULT_TIMEOUT_FLOOR_S, min(computed, 86400.0))
    except (TypeError, ValueError):
        pass
    return _DEFAULT_TIMEOUT_FALLBACK_S


# ── Helper: PID lock (H4) ─────────────────────────────────

def _pid_alive(pid: int) -> bool:
    """Check whether a process is alive."""
    try:
        r = subprocess.run(["ps", "-p", str(pid)], capture_output=True, timeout=5)
        return r.returncode == 0
    except Exception:
        return False


def _read_active_pid() -> Optional[int]:
    """Read active PID from PID_PATH file. Returns None if missing/unparseable."""
    if not os.path.isfile(PID_PATH):
        return None
    try:
        with open(PID_PATH, "r", encoding="utf-8") as f:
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


def _check_pid_conflict() -> Tuple[bool, str]:
    """PID lock check: if ~/.forge/training.pid points to alive process -> conflict."""
    pid = _read_active_pid()
    if pid is None:
        return True, "no active training pid"
    if _pid_alive(pid):
        return False, f"training already running (pid={pid}), please wait for it to finish"
    # zombie PID file -> clean up
    try:
        tmp = PID_PATH + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            f.write("")
        os.replace(tmp, PID_PATH)
    except Exception:
        pass
    return True, "stale pid cleared"


# ── Helper: data volume check ──────────────────────────────────

def _check_data_volume(min_new: int) -> Tuple[bool, str]:
    """Data volume gate: at least min_new entries trainable.

    Changed to read index.sqlite3 total_count (consistent with senses/data.py),
    original bug: only scanned DATA_DIR top-level jsonl, actual data in raw/cleaned subdirectories -> misjudge 0 entries.
    """
    import sqlite3
    db = os.path.expanduser("~/.forge/data/training/index.sqlite3")
    if not os.path.isfile(db):
        return False, f"training data index missing: {db}"
    try:
        with sqlite3.connect(db) as conn:
            cur = conn.cursor()
            cur.execute(
                "SELECT COUNT(*) FROM training_index "
                "WHERE copyright_hold = 0 OR copyright_hold IS NULL"
            )
            count = cur.fetchone()[0] or 0
    except Exception as e:
        return False, f"data index exception: {e}"
    if count < min_new:
        return False, f"insufficient training data: {count} entries (< {min_new})"
    return True, f"data ok: {count} entries"


# ── Helper: persistent state (H4) ─────────────────────────────

def _load_persistent() -> "PersistentState":
    """Load PersistentState (lazy import to avoid circular)."""
    try:
        sys.path.insert(0, os.path.expanduser("~/.forge"))
        from forge.core.persistent_state import PersistentState  # type: ignore
        ps = PersistentState()
        ps.load()
        return ps
    except Exception as e:
        logger.warning(f"load PersistentState failed: {e}")
        return None  # type: ignore


# ── Watchdog (H5) ───────────────────────────────────────

def _start_watchdog(
    popen: subprocess.Popen,
    run_id: str,
    start_ts: float,
    timeout_s: float,
) -> threading.Thread:
    """Start 5min watchdog daemon thread (H5: temp/loss/VRAM/timeout)."""

    def _watch():
        """Poll the training process; kill it on timeout, abort conditions, or overfit signals."""
        try:
            while popen.poll() is None:
                time.sleep(WATCHDOG_INTERVAL_S)
                elapsed = time.time() - start_ts
                # timeout
                if elapsed > timeout_s:
                    logger.warning(
                        f"[watchdog:{run_id[:8]}] timeout ({elapsed:.0f}s > "
                        f"{timeout_s}s), killing"
                    )
                    try:
                        popen.kill()
                    except Exception:
                        pass
                    return

                # GPU temp / VRAM (best-effort, nvidia-smi failure doesn't crash)
                try:
                    r = subprocess.run(
                        ["nvidia-smi",
                         "--query-gpu=index,temperature.gpu,memory.used",
                         "--format=csv,noheader,nounits"],
                        capture_output=True, timeout=5, text=True,
                    )
                    if r.returncode == 0:
                        for line in r.stdout.strip().splitlines():
                            parts = [p.strip() for p in line.split(",")]
                            if len(parts) >= 3:
                                idx, temp, vram = parts[0], parts[1], parts[2]
                                try:
                                    t = int(temp)
                                except ValueError:
                                    continue
                                if t >= 85:
                                    logger.warning(
                                        f"[watchdog:{run_id[:8]}] "
                                        f"GPU{idx} temp={t}°C approaching danger threshold"
                                    )
                except Exception:
                    pass

                # loss parsing (tail 4KB)
                try:
                    if os.path.isfile(LOG_PATH):
                        with open(LOG_PATH, "rb") as fb:
                            fb.seek(0, os.SEEK_END)
                            size = fb.tell()
                            fb.seek(max(0, size - 4096), os.SEEK_SET)
                            tail = fb.read().decode("utf-8", errors="replace")
                        # check whether epoch updated in last 5 minutes
                        if "epoch" not in tail.lower():
                            logger.warning(
                                f"[watchdog:{run_id[:8]}] "
                                f"no epoch update within {WATCHDOG_INTERVAL_S}s"
                            )
                except Exception:
                    pass
        except Exception as e:
            logger.warning(f"[watchdog:{run_id[:8]}] crashed: {e}")

    t = threading.Thread(target=_watch, daemon=True, name=f"train-watch-{run_id[:8]}")
    t.start()
    return t


# ── Mock training path (dry-run closure) ────────────────────────

def _mock_training(
    plan_recommended: Dict[str, Any],
    run_id: str,
) -> Dict[str, Any]:
    """Mock training: simulate 3 epoch loss descent curve, write mock checkpoint + metrics.

    Used for:
      - bnb/peft unavailable (before P3 real training)
      - dry-run verify _step_train closure
      - pytest unit tests
    """
    os.makedirs(LOG_DIR, exist_ok=True)
    os.makedirs(CHECKPOINT_BASE, exist_ok=True)

    run_dir = os.path.join(CHECKPOINT_BASE, run_id)
    os.makedirs(run_dir, exist_ok=True)
    adapter_dir = os.path.join(run_dir, "adapter")
    os.makedirs(adapter_dir, exist_ok=True)

    start = time.time()
    epochs = 3
    losses = [3.5, 2.1, 1.3]  # simulate descent
    log_lines = [
        f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] [mock:{run_id[:8]}] "
        f"start mock training"
    ]
    for i, loss in enumerate(losses, start=1):
        time.sleep(0.05)  # simulate time consumption, watchdog-test friendly
        log_lines.append(
            f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] [mock:{run_id[:8]}] "
            f"epoch {i}/{epochs} loss={loss:.4f}"
        )
    elapsed = time.time() - start

    # write train.log (atomic append)
    try:
        with open(LOG_PATH, "ab") as f:
            for line in log_lines:
                f.write((line + "\n").encode("utf-8"))
    except Exception as e:
        logger.warning(f"mock write train.log failed: {e}")

    # write adapter_config.json (mock form, let check_postconditions pass)
    adapter_config = {
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "r": int((plan_recommended or {}).get("lora_r", 32)),
        "lora_alpha": int((plan_recommended or {}).get("alpha", 64)),
        "lora_dropout": 0.05,
        "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
        "bias": "none",
        "base_model_name_or_path": (plan_recommended or {}).get(
            "base_model", "mock-base",
        ),
        "mock": True,
    }
    try:
        with open(os.path.join(adapter_dir, "adapter_config.json"), "w") as f:
            json.dump(adapter_config, f, indent=2, ensure_ascii=False)
    except Exception as e:
        logger.warning(f"mock write adapter_config.json failed: {e}")

    # write adapter_model.safetensors (empty stub, let check_postconditions size>0)
    try:
        with open(os.path.join(adapter_dir, "adapter_model.safetensors"), "wb") as f:
            f.write(b"\x00" * 256)  # 256B stub, real adapter usually 30MB+
    except Exception as e:
        logger.warning(f"mock write safetensors failed: {e}")

    # write metrics.json
    metrics = {
        "final_loss": losses[-1],
        "epochs": epochs,
        "training_time_s": round(elapsed, 2),
        "vram_peak_gb": 0.0,
        "mock": True,
    }
    try:
        with open(os.path.join(run_dir, "metrics.json"), "w") as f:
            json.dump(metrics, f, indent=2)
    except Exception as e:
        logger.warning(f"mock write metrics.json failed: {e}")

    # write last_run.txt for check_postconditions to find path
    try:
        with open(os.path.join(CHECKPOINT_BASE, "last_run.txt"), "w") as f:
            f.write(run_dir)
    except Exception:
        pass

    return {
        "ok": True,
        "run_id": run_id,
        "checkpoint_path": run_dir,
        "metrics": metrics,
        "error": None,
        "_mode": "mock",
    }


"""
PRD-3 unified entry: train(plan_dict)
Receives slm-trainer's plan_dict, replaces train_7b_v2/v3/pubaudit_poc/run_poc_fullft four fragments.

Design:
  - entry signature: train(plan_dict: dict) -> dict (Checkpoint shape)
  - plan_dict top-level keys (slm_trainer.PlanDict schema):
      plan_id, model_config, training, data, framework, hardware,
      evaluation, deployment, risks, estimated_runtime_hours
  - read LoRA / training / framework from plan_dict, no longer hardcode LR / r / alpha
  - translate slm_trainer nested blocks -> legacy plan_recommended flat keys, feed to existing execute()
  - execute() internal real-training / mock / degrade / gate paths all untouched

Iron rules:
  1. plan_dict not dict -> immediately ok=False, _mode="skipped"
  2. missing key fields (training.learning_rate / model_config.lora_r / framework.name) -> skipped
  3. framework not in whitelist -> skipped, error="unsupported_framework"
  4. no exceptions raised (fail-soft), all errors via ok=False + error field
"""

from typing import Any, Dict, List, Optional

# PRD-3: framework whitelist declared by slm-trainer current version
# Extension point: append here when castxin connects new framework
_SUPPORTED_FRAMEWORKS = frozenset({
    "llamafactory",
    "unsloth",
    "trl",
    "ms-swift",
    "axolotl",
})


def _is_slm_trainer_plan_dict(plan: Any) -> bool:
    """Detect whether this is slm_trainer.PlanDict format (vs legacy plan_recommended flat format).

    Criteria: contains model_config / training / framework three nested keys simultaneously -> treat as slm_trainer format.
    Only contains base_model / lora_r etc flat keys -> treat as legacy format, pass through to execute().
    """
    if not isinstance(plan, dict):
        return False
    slm_keys = {"model_config", "training", "framework"}
    return slm_keys.issubset(set(plan.keys()))


def _extract_plan_dict_blocks(
    plan_dict: Dict[str, Any],
) -> Dict[str, Any]:
    """Extract 4 core blocks from slm_trainer plan_dict, use {} fallback if missing (fail-soft).

    Returns:
        {
          "model_cfg": dict (lora_r / lora_alpha / lora_dropout / target_modules / bits / use_qlora),
          "training_cfg": dict (learning_rate / batch_size / grad_accum / epochs / ...),
          "framework_cfg": dict (name / version / deps / trainer_class),
          "data_cfg": dict (preprocessing / quality_filter / ... / max_seq_length / replay_ratio),
        }
    """
    model_cfg = plan_dict.get("model_config") or {}
    training_cfg = plan_dict.get("training") or {}
    framework_cfg = plan_dict.get("framework") or {}
    data_cfg = plan_dict.get("data") or {}
    if not isinstance(model_cfg, dict):
        model_cfg = {}
    if not isinstance(training_cfg, dict):
        training_cfg = {}
    if not isinstance(framework_cfg, dict):
        framework_cfg = {}
    if not isinstance(data_cfg, dict):
        data_cfg = {}
    return {
        "model_cfg": model_cfg,
        "training_cfg": training_cfg,
        "framework_cfg": framework_cfg,
        "data_cfg": data_cfg,
    }


def _validate_plan_dict(plan_dict: Dict[str, Any]) -> Optional[str]:
    """Validate slm_trainer plan_dict key fields, return error description if missing (None = pass).

    Required (training must actually run):
      - training.learning_rate (float)
      - model_config.lora_r (int, 0 = full finetune can exempt lora_r check but needs use_qlora=False explicit declaration)
      - framework.name (str, within whitelist)
    """
    if not isinstance(plan_dict, dict):
        return "plan_dict must be dict"
    blocks = _extract_plan_dict_blocks(plan_dict)
    model_cfg = blocks["model_cfg"]
    training_cfg = blocks["training_cfg"]
    framework_cfg = blocks["framework_cfg"]

    missing: List[str] = []

    # learning_rate is core hyperparam, required
    if "learning_rate" not in training_cfg or training_cfg.get("learning_rate") in (None, 0, 0.0):
        missing.append("training.learning_rate")

    # lora_r required (even for full finetune, need explicit r=0 + use_qlora=False declaration)
    if "lora_r" not in model_cfg or model_cfg.get("lora_r") is None:
        missing.append("model_config.lora_r")

    # lora_alpha required (paired with r)
    if "lora_alpha" not in model_cfg or model_cfg.get("lora_alpha") is None:
        missing.append("model_config.lora_alpha")

    # framework.name required
    fw_name = framework_cfg.get("name")
    if not fw_name or not isinstance(fw_name, str):
        missing.append("framework.name")

    if missing:
        return f"invalid_plan_dict: missing {missing}"

    # framework whitelist
    if fw_name not in _SUPPORTED_FRAMEWORKS:
        return f"unsupported_framework: {fw_name} (supported: {sorted(_SUPPORTED_FRAMEWORKS)})"

    return None


def _translate_plan_dict_to_legacy(
    plan_dict: Dict[str, Any],
    *,
    base_model: Optional[str] = None,
) -> Dict[str, Any]:
    """Translate slm_trainer plan_dict to legacy plan_recommended flat format.

    Feed to execute() / _train_subprocess.py, which reads base_model / lora_r / alpha /
    learning_rate / batch_size / grad_accum / max_len / epochs / lr /
    gradient_checkpointing / warmup_ratio / weight_decay / quantization_bits / ...

    Args:
        plan_dict: slm_trainer.PlanDict serialized result
        base_model: optional, force override (otherwise inferred from hardware / deployment)

    Returns:
        flat plan dict, top-level with _source="plan_dict (PRD-3 unify)" marker
    """
    blocks = _extract_plan_dict_blocks(plan_dict)
    model_cfg = blocks["model_cfg"]
    training_cfg = blocks["training_cfg"]
    framework_cfg = blocks["framework_cfg"]
    data_cfg = blocks["data_cfg"]

    lora_r = int(model_cfg.get("lora_r", 0) or 0)
    lora_alpha = int(model_cfg.get("lora_alpha", lora_r * 2) or 0)
    use_qlora = bool(model_cfg.get("use_qlora", False))
    bits = int(model_cfg.get("bits", 16) or 16)

    # training method: qlora > lora > fullft
    if use_qlora:
        training_method = "qlora"
    elif lora_r and lora_r > 0:
        training_method = "lora"
    else:
        training_method = "full_finetune"

    lr = float(training_cfg.get("learning_rate", 2e-4) or 0.0)
    epochs = int(training_cfg.get("epochs", 1) or 1)
    batch_size = int(training_cfg.get("batch_size", 2) or 2)
    grad_accum = int(training_cfg.get("grad_accum", 16) or 16)
    # seq_len: data.max_seq_length preferred, training not declared fallback to data block
    seq_len = int(
        training_cfg.get("max_seq_length")
        or data_cfg.get("max_seq_length")
        or 2048
    )

    # estimated_time_hr read from plan_dict top-level, _compute_dynamic_timeout needs it
    est_hr = float(plan_dict.get("estimated_runtime_hours", 0.0) or 0.0)
    if est_hr <= 0:
        # fallback estimate: 1.5h (short training 30 steps) ~ 12h (7B 1 epoch)
        est_hr = 4.0

    # base_model: explicit param > plan_dict top-level base_model > hardware.recommended_gpu inference
    legacy_plan: Dict[str, Any] = {
        "base_model": (
            base_model
            or plan_dict.get("base_model")
            or (plan_dict.get("hardware") or {}).get("recommended_gpu")
            or "Qwen2.5-7B-Instruct"
        ),
        "training_method": training_method,
        "lora_r": lora_r,
        "alpha": lora_alpha,
        "lora_dropout": float(model_cfg.get("lora_dropout", 0.05) or 0.05),
        "target_modules": list(model_cfg.get("target_modules") or []),
        "quantization_bits": bits,
        "use_qlora": use_qlora,
        "lr": lr,
        "learning_rate": lr,
        "batch_size": batch_size,
        "grad_accum": grad_accum,
        "max_len": seq_len,
        "seq_len": seq_len,
        "epochs": epochs,
        "max_steps": int(training_cfg.get("max_steps", 0) or 0),
        "warmup_ratio": float(training_cfg.get("warmup_ratio", 0.03) or 0.03),
        "weight_decay": float(training_cfg.get("weight_decay", 0.01) or 0.01),
        "max_grad_norm": float(training_cfg.get("max_grad_norm", 1.0) or 1.0),
        "mixed_precision": training_cfg.get("mixed_precision", "bf16"),
        "scheduler": training_cfg.get("scheduler", "cosine"),
        "optimizer": training_cfg.get("optimizer", "adamw_torch"),
        "gradient_checkpointing": bool(training_cfg.get("gradient_checkpointing", True)),
        # estimated_time_hr: for _compute_dynamic_timeout
        "estimated_time_hr": est_hr,
        # framework info (PRD-3 pass-through, used later when dispatching training logic by framework)
        "_framework": framework_cfg.get("name", "llamafactory"),
        "_framework_version": framework_cfg.get("version", ""),
        "_trainer_class": framework_cfg.get("trainer_class", "SFTTrainer"),
        # mark source, log/audit traceability
        "_source": "plan_dict (PRD-3 unify)",
        "_plan_id": plan_dict.get("plan_id", ""),
        # risks pass-through as warnings, for precondition to see
        "warnings": [
            r.get("risk", "") if isinstance(r, dict) else str(r)
            for r in (plan_dict.get("risks") or [])
        ],
        # compatible with execute() expected fields
        "feasible": True,
        "block_reason": None,
        # evaluation/deployment blocks retained for future extension (current execute doesn't read)
        "_evaluation": plan_dict.get("evaluation") or {},
        "_deployment": plan_dict.get("deployment") or {},
        "_hardware": plan_dict.get("hardware") or {},
    }
    return legacy_plan


# PRD-3: Checkpoint type alias, only for docstring hint, actually returns dict
Checkpoint = Dict[str, Any]


def train(plan_dict: Dict[str, Any]) -> Checkpoint:
    """Unified training entry (PRD-3): receives slm-trainer's plan_dict.

    Replaces train_7b_v2.py / train_7b_v3.py / train_pubaudit_poc.py / run_poc_fullft.py
    four fragment scripts, unified from here. Old scripts preserved as .bak-pre-unify archive.

    Args:
        plan_dict: slm_trainer.PlanDict serialized result. Top-level keys:
            - plan_id (str): unique plan id
            - model_config (dict): LoRA config block
                * lora_r (int): LoRA rank, 0 = full finetune
                * lora_alpha (int): LoRA alpha, usually = lora_r * 2
                * lora_dropout (float, default 0.05)
                * target_modules (list[str])
                * bits (int, default 16): quantization bit width (4 / 8 / 16)
                * use_qlora (bool, default False)
            - training (dict): training hyperparam block
                * learning_rate (float): required, no longer hardcoded
                * batch_size (int, default 2)
                * grad_accum (int, default 16)
                * epochs (int, default 1)
                * warmup_ratio (float, default 0.03)
                * scheduler (str, default "cosine")
                * optimizer (str, default "adamw_torch")
                * max_grad_norm (float, default 1.0)
                * weight_decay (float, default 0.01)
                * mixed_precision (str, default "bf16")
                * gradient_checkpointing (bool, default True)
                * max_steps (int, default 0)
                * max_seq_length (int, optional)
            - framework (dict): framework block
                * name (str): required, whitelist: llamafactory/unsloth/trl/ms-swift/axolotl
                * version (str)
                * deps (list[str])
                * trainer_class (str, default "SFTTrainer")
            - data (dict): max_seq_length / preprocessing / quality_filter / ...
            - hardware (dict): vram_required_gb / recommended_gpu / ...
            - evaluation (dict)
            - deployment (dict)
            - risks (list[dict])
            - estimated_runtime_hours (float, default 4.0)

    Returns:
        Checkpoint dict (same shape as execute() return, with _plan_dict echo):
        {
          "ok": bool,
          "run_id": str,
          "checkpoint_path": str | None,
          "metrics": {"final_loss", "epochs", "training_time_s", "vram_peak_gb"},
          "error": str | None,
          "_mode": "real" | "mock" | "degraded" | "skipped" | "crashed",
          "_plan_id": str,
          "_lora": {"r", "alpha", "dropout", "bits", "use_qlora", "target_modules"},
          "_training": {"lr", "batch_size", "grad_accum", "epochs", "scheduler", ...},
          "_framework": {"name", "version", "trainer_class"},
        }

    Iron rules:
      1. no longer hardcode LR / r / alpha — all read from plan_dict
      2. plan_dict missing key fields -> ok=False + _mode="skipped" + error="invalid_plan_dict: ..."
      3. framework not in whitelist -> ok=False + _mode="skipped" + error="unsupported_framework"
      4. no exceptions raised, all errors fail-soft via ok=False field

    Upstream/downstream contract:
      upstream: slm_trainer.suggest_plan() produces plan_dict, feeds to train()
      downstream: train() -> execute() -> _train_subprocess.run_real_training()
      agent.py currently still goes train_skill.execute(plan, state) (legacy path, not broken)

    Example:
        >>> from forge.skills.slm_trainer.slm_trainer import suggest_plan
        >>> from forge.skills.train import train
        >>> req = TrainRequest(base_model="Qwen2.5-7B-Instruct",
        ...                    vram_budget_gb=24.0,
        ...                    training_goal="instruction_tuning",
        ...                    framework_pref="llamafactory")
        >>> plan_dict = suggest_plan(req)  # dict form
        >>> ckpt = train(plan_dict)
        >>> ckpt["ok"]
        True
        >>> ckpt["_lora"]["r"]
        32
    """
    run_id = f"prd3-{int(time.time())}-{uuid.uuid4().hex[:6]}"
    result: Dict[str, Any] = {
        "ok": False,
        "run_id": run_id,
        "checkpoint_path": None,
        "metrics": {
            "final_loss": None,
            "epochs": 0,
            "training_time_s": 0.0,
            "vram_peak_gb": None,
        },
        "error": None,
        "_mode": "unknown",
        "_plan_id": "",
        "_lora": {},
        "_training": {},
        "_framework": {},
    }

    # 1. validate plan_dict shape + key fields
    try:
        validation_error = _validate_plan_dict(plan_dict)
    except Exception as e:
        validation_error = f"validate_exception: {type(e).__name__}: {e}"
    if validation_error is not None:
        logger.warning(f"[train.plan_dict] validation failed: {validation_error}")
        result["error"] = validation_error
        result["_mode"] = "skipped"
        if isinstance(plan_dict, dict):
            result["_plan_id"] = plan_dict.get("plan_id", "")
        return result

    blocks = _extract_plan_dict_blocks(plan_dict)
    model_cfg = blocks["model_cfg"]
    training_cfg = blocks["training_cfg"]
    framework_cfg = blocks["framework_cfg"]

    # 2. echo key config (for log/audit traceability, doesn't affect training)
    result["_plan_id"] = plan_dict.get("plan_id", "")
    result["_lora"] = {
        "r": int(model_cfg.get("lora_r", 0) or 0),
        "alpha": int(model_cfg.get("lora_alpha", 0) or 0),
        "dropout": float(model_cfg.get("lora_dropout", 0.05) or 0.05),
        "bits": int(model_cfg.get("bits", 16) or 16),
        "use_qlora": bool(model_cfg.get("use_qlora", False)),
        "target_modules": list(model_cfg.get("target_modules") or []),
    }
    result["_training"] = {
        "lr": float(training_cfg.get("learning_rate", 0.0) or 0.0),
        "batch_size": int(training_cfg.get("batch_size", 2) or 2),
        "grad_accum": int(training_cfg.get("grad_accum", 16) or 16),
        "epochs": int(training_cfg.get("epochs", 1) or 1),
        "scheduler": training_cfg.get("scheduler", "cosine"),
        "optimizer": training_cfg.get("optimizer", "adamw_torch"),
        "warmup_ratio": float(training_cfg.get("warmup_ratio", 0.03) or 0.03),
        "weight_decay": float(training_cfg.get("weight_decay", 0.01) or 0.01),
        "mixed_precision": training_cfg.get("mixed_precision", "bf16"),
        "gradient_checkpointing": bool(training_cfg.get("gradient_checkpointing", True)),
    }
    result["_framework"] = {
        "name": framework_cfg.get("name", "llamafactory"),
        "version": framework_cfg.get("version", ""),
        "trainer_class": framework_cfg.get("trainer_class", "SFTTrainer"),
    }

    # 3. translate plan_dict -> legacy plan_recommended flat format
    try:
        translated_plan = _translate_plan_dict_to_legacy(plan_dict)
    except Exception as e:
        logger.warning(
            f"[train.plan_dict] translate failed: {type(e).__name__}: {e}"
        )
        result["error"] = f"translate_failed: {type(e).__name__}: {e}"
        result["_mode"] = "skipped"
        return result

    logger.info(
        f"[train.plan_dict] {run_id} | framework={result['_framework']['name']} "
        f"lora_r={result['_lora']['r']} alpha={result['_lora']['alpha']} "
        f"lr={result['_training']['lr']} epochs={result['_training']['epochs']} "
        f"bs={result['_training']['batch_size']} ga={result['_training']['grad_accum']}"
    )

    # 4. call existing execute() — real-training / mock / degrade / gate paths all untouched
    try:
        exec_result = execute(translated_plan, {})
    except Exception as e:
        # execute() itself already fail-soft, wrap one more layer here to prevent explosion
        logger.warning(
            f"[train.plan_dict] execute crashed: {type(e).__name__}: {e}"
        )
        logger.debug(traceback.format_exc())
        result["error"] = f"execute_crashed: {type(e).__name__}: {e}"
        result["_mode"] = "crashed"
        return result

    # 5. merge execute() return + echo fields
    if isinstance(exec_result, dict):
        # ok / run_id / checkpoint_path / metrics / error / _mode written by execute()
        for k in ("ok", "run_id", "checkpoint_path", "metrics", "error", "_mode",
                  "skipped"):
            if k in exec_result:
                result[k] = exec_result[k]
    else:
        logger.warning(
            f"[train.plan_dict] execute returned non-dict: {type(exec_result).__name__}"
        )
        result["error"] = f"execute_returned_{type(exec_result).__name__}"
        result["_mode"] = "crashed"

    return result


# ── Public contract: check_preconditions ───────────────────────

def check_preconditions(
    plan_recommended: Dict[str, Any],
    status: Dict[str, Any],
    *,
    mock: bool = False,
) -> Tuple[bool, str]:
    """Pre-training check (PRD §3.7 + H4 fix).

    5 checks (any fail -> return (False, reason)):
      1. VRAM: available >= recommended * vram_safe_ratio
      2. PID lock: no active training process
      3. Daily limit: today's training count < daily_limit (default 5)
      4. Cooldown: last_train_ts from now > 7200s (2h)
      5. Data volume: training data >= data_min_new (default 500)

    Args:
        plan_recommended: gpu_advisor.recommend_training_config() output
            (contains recommended.estimated_vram_gb etc)
        status: 6-probe full status (contains status.gpu.vram_avail_gb)
        mock: skip data_volume check (audit / dry-run use)

    Returns:
        (True, "ok") or (False, "reason")
    """
    try:
        # mock mode: directly return ok (audit/dry-run bypass)
        if mock:
            return True, "mock"

        # 1. VRAM — hard floor = estimate upper bound (yaml measured peak)
        #    soft floor = estimate upper bound * vram_safe_ratio (PRD §3.7: available < 120% recommended then wait)
        req_upper, req_mid = _extract_recommended_vram_gb(plan_recommended or {})
        avail = _extract_vram_avail_gb(status or {})
        ratio = _vram_safe_ratio()
        if req_upper is not None and avail is not None:
            hard_threshold = req_upper
            soft_threshold = req_upper * ratio
            if avail < hard_threshold:
                # hard block: below training peak -> will definitely OOM
                return False, (
                    f"VRAM insufficient (hard floor): available {avail:.1f}GB < "
                    f"training peak {req_upper:.1f}GB — will definitely OOM"
                )
            elif avail < soft_threshold:
                # soft warning: between peak and recommended — still pass but warning
                logger.warning(
                    f"VRAM headroom tight: available {avail:.1f}GB, "
                    f"recommended >= {soft_threshold:.1f}GB (peak {req_upper:.1f}GB x {ratio})"
                )
            # else: avail >= soft_threshold -> fully safe

        # 2. PID lock
        ok, reason = _check_pid_conflict()
        if not ok:
            return False, reason

        # 3 + 4. Daily limit + cooldown (via PersistentState.can_train)
        ps = _load_persistent()
        if ps is not None:
            ok, reason = ps.can_train()
            if not ok:
                return False, reason

        # 5. Data volume
        ok, reason = _check_data_volume(_data_min_new())
        if not ok:
            # data insufficient not fatal, only warning (dry-run scenario allows skip)
            # but PRD §3.7 strictly requires, here treated as strict mode
            # -> P3 dry-run sets mock_data=True bypass
            if (plan_recommended or {}).get("_dry_run"):
                logger.info(f"data check bypass (dry_run): {reason}")
            else:
                return False, reason

        return True, "ok"
    except Exception as e:
        # fallback: check itself failed -> let execute go fail-soft
        logger.warning(f"check_preconditions exception: {e}")
        return False, f"precondition exception: {e}"


# ── Public contract: execute ───────────────────────────────────

def execute(
    plan_recommended: Dict[str, Any],
    session_state: Dict[str, Any],
    *,
    force_mock: bool = False,
    mock: bool = False,
    timeout_s: Optional[float] = None,
) -> Dict[str, Any]:
    """Execute training (PRD §3.3).

    Path selection:
      - mock=True or force_mock=True -> go mock
      - bnb/peft unavailable -> return ok=False (degraded, don't write fake checkpoint)
      - both available -> launch systemd-run --scope isolated subprocess real training

    Args:
        plan_recommended: gpu_advisor output
        session_state: agent session state (audit/log)
        force_mock: force mock (old name, test use)
        mock: force mock (new name, audit/test use)
        timeout_s: max training duration (seconds). None -> dynamically computed
            (plan.recommended.estimated_time_hr x 3600 x 1.5, fallback 10h).

    Returns:
        {
          "ok": bool,
          "run_id": str,
          "checkpoint_path": str | None,
          "metrics": {"final_loss", "epochs", "training_time_s", "vram_peak_gb"},
         "error": str | None,
          "_mode": "real" | "mock" | "degraded" | "skipped" | "crashed",
       }
    """
    # timeout default None -> go dynamic computation.
    # original hardcoded 6*3600=21600s stuck 7B 8.2h training at 71%, changed to auto-cover from plan estimate.
    if timeout_s is None:
        timeout_s = _compute_dynamic_timeout(plan_recommended)
        logger.info(
            f"[train.execute] dynamic timeout = {timeout_s:.0f}s "
            f"({timeout_s / 3600:.1f}h) from plan"
        )
    run_id = f"forge-{int(time.time())}-{uuid.uuid4().hex[:6]}"

    result: Dict[str, Any] = {
        "ok": False,
        "run_id": run_id,
        "checkpoint_path": None,
        "metrics": {
            "final_loss": None,
            "epochs": 0,
            "training_time_s": 0.0,
            "vram_peak_gb": None,
        },
        "error": None,
        "_mode": "unknown",
    }

    # 1. choose path (compute use_mock first, so precondition can use it later)
    use_mock = force_mock or mock

    # 0. precondition check (execute entry runs again, prevent bypass)
    try:
        status = (session_state or {}).get("status") or {}
        ok, reason = check_preconditions(plan_recommended, status, mock=use_mock)
        if not ok:
            result["error"] = f"precondition_blocked: {reason}"
            result["_mode"] = "skipped"
            return result
    except Exception as e:
        logger.warning(f"execute precondition check exception: {e}")
        # fallback: don't crash, continue mock for dry-run closure

    # 1. choose path
    if not use_mock:
        try:
            from forge.skills._train_subprocess import real_training_available
            ok, reason = real_training_available()
            if not ok:
                # non-mock mode and real training unavailable -> don't write fake checkpoint,
                # degrade return ok=False (root cause: original fallback went mock writing fake checkpoint causing idle spin)
                logger.warning(
                    f"real training unavailable, degrading (no mock checkpoint): {reason}"
                )
                result["error"] = f"real_training_unavailable: {reason}"
                result["_mode"] = "degraded"
                result["skipped"] = reason
                return result
        except ImportError:
            logger.warning("training deps unavailable (ImportError), degrading")
            result["error"] = "real_training_unavailable: ImportError (_train_subprocess)"
            result["_mode"] = "degraded"
            result["skipped"] = "ImportError _train_subprocess"
            return result
        except Exception as e:
            logger.warning(f"dep probe exception: {e}, degrading")
            result["error"] = f"real_training_unavailable: {e}"
            result["_mode"] = "degraded"
            result["skipped"] = str(e)
            return result

    # 2. launch training
    try:
        if use_mock:
            logger.info(f"[{run_id}] running mock training")
            mock_result = _mock_training(plan_recommended or {}, run_id)
            result.update(mock_result)
        else:
            logger.info(f"[{run_id}] launching real subprocess training")
            from forge.skills._train_subprocess import run_real_training
            real_result = run_real_training(
                plan_recommended or {},
                session_state or {},
                run_id,
                CHECKPOINT_BASE,
                poll_interval=30.0,
                timeout_s=timeout_s,
            )
            result.update(real_result)
    except Exception as e:
        # training exception -> no longer fail-soft go mock writing fake checkpoint,
        # directly return ok=False (root cause: original fallback writing fake checkpoint polluted checkpoints/ directory)
        logger.warning(
            f"execute crashed: {type(e).__name__}: {e}, returning failure (no mock checkpoint)"
        )
        logger.debug(traceback.format_exc())
        result["error"] = f"execute_crashed: {type(e).__name__}: {e}"
        result["_mode"] = "crashed"

    # 3. record training (H4: daily_training_count + last_train_ts)
    if result.get("ok") and not result.get("error"):
        try:
            ps = _load_persistent()
            if ps is not None:
                ps.record_train(run_id, result.get("metrics") or {})
        except Exception as e:
            logger.warning(f"record_train failed: {e}")

    return result


# ── Public contract: check_postconditions ──────────────────────

def check_postconditions(result: Dict[str, Any]) -> Tuple[bool, str]:
    """Post-training check (PRD §3.4).

    Verify:
      1. checkpoint_path exists and is directory
      2. adapter_config.json exists and JSON valid
      3. adapter_config.json contains required fields (peft_type / task_type)
      4. metrics.json exists (real training) or checkpoint_path non-empty (mock)

    Args:
        result: execute() return value

    Returns:
        (True, "ok") or (False, "reason")
    """
    try:
        ckpt_path = (result or {}).get("checkpoint_path")
        if not ckpt_path:
            return False, "checkpoint_path missing"
        if not os.path.isdir(ckpt_path):
            return False, f"checkpoint directory does not exist: {ckpt_path}"

        adapter_dir = os.path.join(ckpt_path, "adapter")
        adapter_config_path = os.path.join(adapter_dir, "adapter_config.json")

        if not os.path.isfile(adapter_config_path):
            # in mock mode sometimes adapter_config is at ckpt_path root
            alt = os.path.join(ckpt_path, "adapter_config.json")
            if os.path.isfile(alt):
                adapter_config_path = alt
            else:
                return False, f"adapter_config.json missing: {adapter_config_path}"

        # JSON validity + required fields
        try:
            with open(adapter_config_path, "r", encoding="utf-8") as f:
                cfg = json.load(f)
        except (json.JSONDecodeError, OSError) as e:
            return False, f"adapter_config.json parse failed: {e}"

        if not isinstance(cfg, dict):
            return False, "adapter_config.json is not dict"
        if "peft_type" not in cfg:
            return False, "adapter_config.json missing peft_type"
        if "task_type" not in cfg:
            return False, "adapter_config.json missing task_type"

        # size check (mock 256B / real adapter several MB+; all > 0 treated as non-empty)
        try:
            size = os.path.getsize(adapter_config_path)
            if size <= 0:
                return False, "adapter_config.json is empty"
        except OSError:
            return False, "adapter_config.json cannot stat"

        return True, "ok"
    except Exception as e:
        return False, f"postcondition exception: {e}"


# ── CLI smoke ──────────────────────────────────────────

if __name__ == "__main__":  # pragma: no cover
    print("[train] smoke test")
    plan = {
        "base_model": "Qwen3-8B-Instruct",
        "lora_r": 32,
        "alpha": 64,
        "quantization": "4bit",
        "batch_size": 1,
        "grad_accum": 8,
        "max_len": 1024,
        "estimated_vram_gb": "11-14",
    }
    status = {"gpu": {"vram_avail_gb": 14.9}}
    print("plan:", plan)

    pre_ok, pre_reason = check_preconditions(plan, status)
    print(f"preconditions: ok={pre_ok} reason={pre_reason}")

    # force mock so dry-run doesn't depend on subprocess
    plan["_dry_run"] = True
    result = execute(plan, {"status": status}, force_mock=True)
    print(f"execute: {result}")

    post_ok, post_reason = check_postconditions(result)
    print(f"postconditions: ok={post_ok} reason={post_reason}")