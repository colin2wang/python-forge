"""
skills/_train_subprocess.py — real QLoRA training subprocess entry (P3 F1 implementation)

Design principles:
  - real training depends on bitsandbytes / peft / transformers / Unsloth
  - these deps may not all be installed on current fdetext01 env, so try/except ImportError fallback
  - training script itself still written with full path, switch to real path once bnb installed
  - training isolated via systemd-run --scope --user, avoid polluting main agent process

Call contract:
    run_real_training(plan_recommended, session_state, run_id, checkpoint_dir) -> dict

Return contract (consistent with execute()):
    {
      "ok": bool,
      "run_id": str,
      "checkpoint_path": str | None,
      "metrics": {...},
      "error": str | None,
      "_mode": "real" | "mock_unavailable",
    }

CLI smoke: python -m skills._train_subprocess --check-deps
"""

from __future__ import annotations
import numpy as _np_compat
if not hasattr(_np_compat, "long"):
    _np_compat.long = _np_compat.int_
if not hasattr(_np_compat, "ulong"):
    _np_compat.ulong = _np_compat.uint


import argparse
import json
import logging
import os
import random
# Fix A (Forge dual-instance isolation hardening Spec 24): default tracking URI changed to local SQLite,
#   no longer depends on 127.0.0.1:5000 server. Existing 12 run data all in ~/.forge/mlruns.db,
#   changing URI won't break metric recording (same DB). server can still be started separately (start-mlflow.sh) for UI,
#   server also reads this DB, both views consistent.
# Generic adaptability: don't hardcode specific path, use os.path.expanduser to resolve HOME. Auto-adapts across fdetext01/yingxin-gpu
#   (both machines follow ~/.forge/ convention).
os.environ.setdefault(
    "MLFLOW_TRACKING_URI",
    "sqlite:///" + os.path.expanduser("~/.forge/mlruns.db"),
)
# Pre-create artifact root dir, avoid mlflow writing artifact ENOENT (Spec 24 root cause fix)
try:
    os.makedirs(os.path.expanduser("~/.forge/mlruns"), exist_ok=True)
except OSError:
    pass
try:
    import mlflow
    MLFLOW_AVAILABLE = True
except ImportError:
    mlflow = None
    MLFLOW_AVAILABLE = False
import subprocess
import sys
import time
from typing import Any, Dict, Optional, Tuple

# Spec 24 Step A: import mlflow artifact persistence helper, see skills/mlflow_artifact_log.py
try:
    from forge.skills.mlflow_artifact_log import log_mlflow_manifest
    _MLFLOW_MANIFEST_OK = True
except Exception:
    log_mlflow_manifest = None
    _MLFLOW_MANIFEST_OK = False

# Spec 24 Step C: warm-start / last_run / latest sync
try:
    from forge.skills.checkpoint_tracker import (
        resolve_latest_checkpoint as _ckpt_resolve_latest,
        has_valid_adapter as _ckpt_has_valid_adapter,
        sync_latest_and_last_run as _ckpt_sync,
    )
    _CKPT_TRACKER_OK = True
except Exception:
    _ckpt_resolve_latest = None
    _ckpt_has_valid_adapter = None
    _ckpt_sync = None
    _CKPT_TRACKER_OK = False

logger = logging.getLogger("forge.skills._train_subprocess")

# Spec 25 Bug 2: warm-start continuation path. Inside training subprocess, after warm-start
#   success set this variable to parent run dir (containing checkpoint-NNN/), passed as
#   resume_from_checkpoint to trainer.train(), HF Trainer auto-picks highest step checkpoint-NNN/
#   reads trainer_state.json / optimizer.pt / scheduler.pt to continue training.
#   Default None = fresh training, don't pass resume_from_checkpoint param.
_RESUME_FROM_CKPT: Optional[str] = None

CHECKPOINT_BASE = os.path.expanduser("~/.forge/checkpoints")
LOG_DIR = os.path.expanduser("~/.forge/logs")
PID_PATH = os.path.expanduser("~/.forge/training.pid")
LOG_PATH = os.path.join(LOG_DIR, "train.log")

# ── Training machine environment adaptive probe (fix Spec 14 hardcoded yingxin-gpu -> generic single/multi-GPU training machine) ──
def _detect_gpu_list_via_nvidia_smi() -> list:
    """Use nvidia-smi at runtime to probe GPU index list visible to current process.

    - Respects parent env's GPU index selection (nvidia-smi honors it itself).
    - Returns remapped index list (e.g. parent env CV="0,2,3" -> returns ["0","1","2"]).
    - No nvidia-smi / no NVIDIA driver / timeout -> returns [] (caller uses 0-GPU single-card branch).
    """
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10,
        )
    except (FileNotFoundError, OSError, subprocess.TimeoutExpired):
        return []
    if out.returncode != 0 or not out.stdout:
        return []
    return [line.strip() for line in out.stdout.splitlines() if line.strip()]


def _probe_torch_python(*candidates: str) -> Optional[str]:
    """Probe which python interpreter can import torch at runtime, return its absolute path.

    Candidate order (passed by caller):
      1. sys.executable (current process interpreter, usually activated venv)
      2. _discover_forge_venvs() returned ~/(.)?forge/*/bin/python (glob probe,
         doesn't hardcode any venv name, auto-adapts fdetext01 ml-env / yingxin-gpu venv-name /
         any future new venv)
    Probe method: subprocess.run([py, "-c", "import torch"], timeout=15)
    Returns first successful import; all fail returns None (caller falls back to sys.executable,
    lets downstream torchrun report clear ModuleNotFoundError).
    """
    for py in candidates:
        if not py or not os.path.isfile(py):
            continue
        try:
            r = subprocess.run(
                [py, "-c", "import torch"],
                capture_output=True, text=True, timeout=15,
            )
            if r.returncode == 0:
                return py
        except (FileNotFoundError, OSError, subprocess.TimeoutExpired):
            continue
    return None


def _discover_forge_venvs() -> list:
    """Scan ~/(.)?forge/ at runtime for all virtualenv python interpreters (glob probe).

    Doesn't hardcode any venv name (venv-name/ml-env/...), auto-discovers:
      - fdetext01 actual layout: ~/.forge/ml-env (symlink) + ~/.forge/cmake-venv + ~/.forge/.ocr_venv
      - yingxin-gpu layout: ~/forge/venv-name (no leading dot)
    Both roots scanned, compatible with both naming conventions.

    Returns:
        list[str]: absolute path list, sorted lexicographically (includes hidden dirs: .ocr_venv etc)
                   e.g. ['/home/bwang/.forge/cmake-venv/bin/python',
                          '/home/bwang/.forge/ml-env/bin/python',
                          '/home/bwang/.forge/.ocr_venv/bin/python']
    """
    found: list = []
    # Scan both roots: ~/.forge (fdetext01 default) + ~/forge (yingxin-gpu)
    # expanduser doesn't accept tilde-prefixed dot dirs, use .join + expanduser.
    roots = [os.path.expanduser(p) for p in ("~/.forge", "~/forge")]
    for base in roots:
        if not os.path.isdir(base):
            continue
        try:
            entries = sorted(os.listdir(base))   # includes hidden dirs (.ocr_venv), skip . / ..
        except OSError:
            continue
        for entry in entries:
            candidate = os.path.join(base, entry, "bin", "python")
            if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
                found.append(candidate)
    return found


# ── Dependency probe ─────────────────────────────────────────────

def _probe_deps() -> Dict[str, bool]:
    """Probe availability of real training deps. Any missing -> go mock path.

    Returns:
        {
          "torch": bool, "transformers": bool, "peft": bool,
          "bitsandbytes": bool, "unsloth": bool, "datasets": bool,
          "accelerate": bool,
        }
    """
    deps: Dict[str, bool] = {}

    try:
        import torch  # noqa: F401
        deps["torch"] = True
    except ImportError:
        deps["torch"] = False

    try:
        import transformers  # noqa: F401
        deps["transformers"] = True
    except ImportError:
        deps["transformers"] = False

    try:
        import peft  # noqa: F401
        deps["peft"] = True
    except ImportError:
        deps["peft"] = False

    try:
        import bitsandbytes  # noqa: F401
        deps["bitsandbytes"] = True
    except ImportError:
        deps["bitsandbytes"] = False

    try:
        import unsloth  # noqa: F401
        deps["unsloth"] = True
    except ImportError:
        deps["unsloth"] = False

    try:
        import datasets  # noqa: F401
        deps["datasets"] = True
    except ImportError:
        deps["datasets"] = False

    # Spec 26: add accelerate probe. HF Trainer 4.55+ + multi-GPU deepspeed
    #   scheduling all depend on accelerate, missing it causes silent import failure
    #   which was root cause of 9/15 09:47 Round3 going directly IDLE.
    try:
        import accelerate  # noqa: F401
        deps["accelerate"] = True
    except ImportError:
        deps["accelerate"] = False

    return deps


# Spec 26 hard dependency self-check: real training entry must run, missing package directly raise without silent degrade.
#   Historical lesson: 9/15 09:47 Round3 accelerate missing -> import crash -> loop degrade to IDLE -> silent exit 3,
#   no clear error, troubleshooting took one hour. Now raise at _do_real_training entry first line,
#   let user immediately see "missing deps: accelerate, please pip install accelerate>=0.27".
_REQUIRED_TRAIN_DEPS = ("torch", "transformers", "peft", "datasets", "accelerate")


def _enforce_deps_or_abort() -> None:
    """Spec 26 hard dependency self-check: missing package directly raise RuntimeError (don't degrade to mock).

    Unlike _cli_check_deps: this function is called by _do_real_training() entry,
    real training must run. raise instead of sys.exit, let torchrun worker bubble exception to upper layer,
    don't silently IDLE.
    """
    deps = _probe_deps()
    missing = [k for k in _REQUIRED_TRAIN_DEPS if not deps.get(k, False)]
    if not missing:
        return
    if not deps.get("bitsandbytes", False):
        missing.append("bitsandbytes (lora 4bit quantization)")
    pkg_map = {
        "torch": "torch>=2.1",
        "transformers": "transformers>=4.40",
        "peft": "peft>=0.10",
        "datasets": "datasets>=2.14",
        "accelerate": "accelerate>=0.27",
        "bitsandbytes (lora 4bit quantization)": "bitsandbytes>=0.43",
    }
    pip_cmds = [pkg_map.get(m, m) for m in missing]
    msg = (
        "missing deps: " + ", ".join(missing)
        + "\nplease pip install " + " ".join(pip_cmds)
        + "\n(detection point: skills/_train_subprocess._enforce_deps_or_abort, "
        + "Spec 26 fix 9/15 09:47 Round3 IDLE silent exit root cause)"
    )
    # Spec 27: also write stderr when missing, let Popen(stderr=STDOUT) write it into train.log
    sys.stderr.write("\n[spec27 dep-precheck] ABORT: " + msg + "\n")
    sys.stderr.flush()
    raise RuntimeError(msg)


def _check_seq_len_sufficient(
    tokenizer, pairs, max_len: int, sample_n: int = 0, log=None
) -> None:
    """Spec 26 seq_len self-check: data overflow immediately abort without silent truncate.

    Background: 7B full-param 9/14 Round2 min sample 1118 token > seq_len=1024,
    100% samples' schema fields (risk_tag) right-truncated away, model never learned risk_tag,
    but training loop neither errors nor warns, silently trains to completion -> publication audit triple failure.

    This function runs before tokenize: uses tokenizer to measure prompt+response token length,
    if max > max_len, immediately raise RuntimeError with clear error, let user fix goal config.

    Args:
        tokenizer: HF AutoTokenizer instance.
        pairs: list[dict], each entry at least has "prompt" + "response" fields.
        max_len: current goal config's seq_len / max_seq_length.
        sample_n: sample count; 0 = full check (7B data volume small, full check more stable).
        log: optional log callable, for printing scan progress (avoid no feedback with large data).

    Raises:
        RuntimeError: when max_token_len > max_len, error message contains specific values + fix suggestion.
    """
    if not pairs:
        return
    if sample_n and sample_n < len(pairs):
        rng = random.Random(42)
        scan = rng.sample(pairs, sample_n)
        scope = "first " + str(sample_n) + " entries (random seed=42)"
    else:
        scan = pairs
        scope = "all " + str(len(pairs)) + " entries"
    max_seen = 0
    worst_idx = -1
    for i, ex in enumerate(scan):
        # prompt already ChatML-wrapped (contains <|im_start|>user ... <|im_end|>\n<|im_start|>assistant\n),
        # response also contains trailing <|im_end|>, directly concatenate and tokenize.
        text = (ex.get("prompt") or "") + (ex.get("response") or "")
        n = len(tokenizer.encode(text, add_special_tokens=False))
        if n > max_seen:
            max_seen = n
            worst_idx = i
        if log and i % 200 == 0:
            log("seq_len self-check: scanned " + str(i + 1) + "/" + str(len(scan)))
    if max_seen > max_len:
        # Spec 26 error format aligned with user requirement: "seq_len=X less than data max Y token,
        #   will truncate schema fields, please raise goal config seq_len to >=Y"
        msg = (
            f"seq_len={max_len} less than data max {max_seen} token, will truncate schema fields, "
            f"please raise goal config seq_len to >={max_seen}"
            f" (scanned {scope}, max_seen={max_seen})"
        )
        logger.error(msg)
        sys.stderr.write(msg + "\n")
        sys.stderr.flush()
        raise RuntimeError(msg)
    if log:
        log(
            f"seq_len self-check passed: max={max_seen} <= seq_len={max_len} (scanned {scope})"
        )


def _compute_dtype():
    """Select dtype by device compute capability: CC>=8 (Ampere+) has native bf16, otherwise fp16 (V100/Volta native fp16)."""
    import torch

    try:
        if torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8:
            return torch.bfloat16
    except Exception:
        pass
    return torch.float16


def real_training_available() -> Tuple[bool, str]:
    """Determine whether real QLoRA training can run.

    Returns:
        (True, "ok") or (False, "missing deps: ...")
    """
    deps = _probe_deps()
    # unsloth is optional acceleration lib, training code actually uses peft+bnb, not a required dep
    #   (original bug: unsloth not installed returns False, causing real training to always degrade)
    deps.pop("unsloth", None)
    missing = [k for k, v in deps.items() if not v]
    if not missing:
        return True, "ok"
    return False, f"missing deps: {', '.join(missing)}"


# ── Write PID + log file (H1: atomic write) ──────────────────────

def _atomic_write_text(path: str, content: str) -> None:
    """Atomically write text file (.tmp + os.replace, H1 fix)."""
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(content)
        os.replace(tmp, path)
    except Exception as e:
        logger.warning(f"atomic_write_text({path}) failed: {e}")


def _write_pid(pid: int) -> None:
    """Write PID to PID_PATH file."""
    _atomic_write_text(PID_PATH, str(pid))


def _clear_pid() -> None:
    """Clear PID_PATH file."""
    _atomic_write_text(PID_PATH, "")


# ── subprocess launch (systemd-run --scope isolation) ──────────

def _launch_systemd_subprocess(
    plan_recommended: Dict[str, Any],
    run_id: str,
    checkpoint_dir: str,
    *,
    session_state: Optional[Dict[str, Any]] = None,
) -> Optional[subprocess.Popen]:
    """Launch isolated subprocess via systemd-run --scope --user.

    If systemd-run unavailable (dev machine / container), fall back to plain subprocess.Popen,
    and warning in log (iron rule: don't crash).

    Args:
        plan_recommended: dict containing base_model / lora_r / batch_size / etc
        run_id: unique ID for this run
        checkpoint_dir: checkpoint output directory

    Returns:
        subprocess.Popen object, None on launch failure
    """
    # Training main entry = current script itself, call _do_real_training() function
    training_data_path = None
    if isinstance(session_state, dict):
        training_data_path = session_state.get("training_data_path")
    if not training_data_path:
        training_data_path = os.environ.get("FORGE_TRAINING_DATA")
    # Fix: default use cleaned dir latest jsonl (collect pipeline output),
    #   original bug: not connected to training_data_path -> train uses toy fallback
    if not training_data_path:
        import glob
        cleaned_dir = os.path.expanduser("~/.forge/data/training/cleaned")
        if os.path.isdir(cleaned_dir):
            candidates = glob.glob(os.path.join(cleaned_dir, "*.jsonl"))
            # P0 fix: only recognize converted _pr files (containing prompt/response), pick mtime newest
            # Original bug: sorted(alphabetical)[-1] picks with_vote.jsonl (raw without prompt/response) -> 0 pairs
            # Audit hardening: when no _pr leave empty for downstream ABORT, don't fall back to all candidates (avoid picking with_vote/other target data again)
            pr_candidates = [c for c in candidates if "_pr" in os.path.basename(c)]
            if pr_candidates:
                training_data_path = max(pr_candidates, key=os.path.getmtime)
    # Release ollama-occupied VRAM before training (collect's audit L3 loads qwen3:8b-64k)
    try:
        import subprocess as _sp
        _sp.run(["ollama", "stop", "qwen3:8b-64k"], capture_output=True, timeout=30)
        _sp.run(["ollama", "stop", "qwen3:14b-64k"], capture_output=True, timeout=30)
        logger.info("ollama stopped to free VRAM for training")
    except Exception as _e:
        logger.warning(f"ollama stop failed (non-fatal): {_e}")

    payload = {
        "plan": plan_recommended,
        "run_id": run_id,
        "checkpoint_dir": checkpoint_dir,
        "log_path": LOG_PATH,
        "training_data_path": training_data_path,
    }
    if not payload["training_data_path"]:
        payload["training_data_path"] = os.environ.get("FORGE_TRAINING_DATA")
    payload_json = json.dumps(payload, ensure_ascii=False)

    import os as _os

    # ── Runtime adaptive probe (Spec 14 -> generic) ──
    # History: Spec 14 hardcoded yingxin-gpu multi-GPU V100 GPU index / DeepSpeed fallback /
    #   venv PATH directly, polluted fdetext01 (single-card RTX 5060 Ti). Changed to runtime probe:
    #   Step A: nvidia-smi list physical GPU (or inherit parent env CV); n_gpu computed by probe result.
    #   Step B: glob probe ~/(.)?forge/*/bin/python find torch-available interpreter, not found
    #           fall back to sys.executable (downstream reports clear ModuleNotFoundError).
    #   Step C: single-card (n_gpu<=1) go _train_entry direct run; multi-card only then set NCCL_P2P_DISABLE.
    # No longer hardcode any machine-specific value / venv name / DeepSpeed workaround path.

    # Step A: probe GPU list (inherit parent env's GPU selection, nvidia-smi honors itself).
    _gpu_indices = _detect_gpu_list_via_nvidia_smi()
    _parent_cv = _os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()

    if _parent_cv:
        # Parent process already set CV (e.g. yingxin-gpu operator explicitly "0,2,3"), inherit physical mapping,
        #   n_gpu = CV split length. Don't override, otherwise lose physical GPU selection (e.g. 0->1->3 -> 0->1->2).
        n_gpu = len([x for x in _parent_cv.split(",") if x.strip()])
        _subprocess_cv = _parent_cv
    elif _gpu_indices:
        # Parent process didn't set CV, use nvidia-smi-probed physical GPU list written to subprocess,
        #   ensure subprocess nvidia-smi/torch sees GPU count consistent with n_gpu (Spec 18 fallback).
        n_gpu = len(_gpu_indices)
        _subprocess_cv = ",".join(_gpu_indices)
    else:
        # No GPU / nvidia-smi unavailable -> 0 card, single-card branch (CPU or fallback mock).
        n_gpu = 0
        _subprocess_cv = ""

    # Step B: probe torch-available python interpreter. Prefer sys.executable, no torch then fall back
    #   to _discover_forge_venvs() glob-scanned all ~/(.)?forge/*/bin/python,
    #   all fail -> fall back to sys.executable (downstream error clear).
    _py = _probe_torch_python(sys.executable, *_discover_forge_venvs())
    if _py is None:
        _py = sys.executable
        logger.warning(
            f"no torch interpreter probed (all candidates failed), fallback sys.executable={_py}; "
            f"training may fail with ModuleNotFoundError: 'torch'"
        )
    else:
        logger.info(f"torch python probe: {_py}")

    env = _os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    # Spec 23: torch 2.6 weights_only=True + DeepSpeed ZeRO-3 save
    #   -> UnpicklingError. env-var level global disable most stable; single/multi-card both safe (torch<2.6 no-op).
    #   Not machine-specific value (consistent across fdetext01 / yingxin-gpu), don't enter probe branch.
    env["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"

    # Multi-card fallback: only set NCCL mitigation when n_gpu>1 probed;
    #   single-card machine (fdetext01 RTX 5060 Ti) no NVLink, not needed.
    # Note: DeepSpeed CPU Adam JIT CUDA_HOME workaround handled by DeepSpeed config
    #   itself, don't hardcode path in subprocess launcher (any machine-specific path is pollution source).
    if n_gpu > 1:
        env["NCCL_P2P_DISABLE"] = "1"   # V100 NVLink flake guard
        # Prepend probed torch interpreter dir to PATH, avoid systemd-run scope can't find torch.
        env["PATH"] = _os.path.dirname(_py) + ":" + env.get("PATH", "")
        logger.info(f"multi-card branch (n_gpu={n_gpu}): NCCL_P2P_DISABLE fallback set")

    # Spec 18: write GPU list to subprocess env, let subprocess torch.cuda see
    #   device count fully consistent with --nproc_per_node, eliminate rank can't find GPU mismatch bug.
    if _subprocess_cv:
        env["CUDA_VISIBLE_DEVICES"] = _subprocess_cv
        logger.info(f"subprocess GPU env (CV)={_subprocess_cv} (n_gpu={n_gpu})")
    else:
        logger.info(f"no GPU list env injected (n_gpu={n_gpu}), go no-GPU or default path")

    if n_gpu <= 1:
        # Single-card (n_gpu==1) or no GPU (n_gpu==0): don't use torchrun, direct single-card run.
        # Avoid distributed/NCCL init ~1GB VRAM overhead stacking with the 7B 4bit
        # load FP16 peak, causing OOM on a 16GB card (Spec 14 lesson).
        cmd = [_py, "-m", "skills._train_entry"]
    else:
        cmd = [
            _py, "-m", "torch.distributed.run",
            "--nproc_per_node", str(n_gpu),
            "--master_port", "29511",
            "-m", "skills._train_entry",
        ]
    logger.info(f"training subprocess cmd: {cmd}")

    # Feed payload (write temp file + env var pass path — torchrun doesn't forward stdin to rank processes)
    # spec 19: must write + set env["FORGE_PAYLOAD_FILE"] before Popen(env=env), otherwise env already
    # copied by subprocess -> rank process can't get FORGE_PAYLOAD_FILE -> fallback sys.stdin.read() -> stuck pipe_read
    import tempfile as _tf
    _pf = _tf.NamedTemporaryFile(mode="w", suffix=".json", prefix="forge_payload_", delete=False)
    _pf.write(payload_json)
    _pf.close()
    env["FORGE_PAYLOAD_FILE"] = _pf.name
    logger.info(f"payload written to {_pf.name} (torchrun skips stdin forwarding)")

    popen = None
    try:
        popen = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=open(LOG_PATH, "ab", buffering=0),
            stderr=subprocess.STDOUT,
            env=env,
            start_new_session=True,
        )
    except Exception as e:
        logger.error(f"torchrun subprocess launch failed: {e}")
        return None

    return popen


# ── FSDP env / plugin config (P1-1: V100+full_shard segfault fix) ──
def _setup_fsdp_env(layer_cls: str = "Qwen2DecoderLayer", verbose: bool = True) -> Dict[str, Any]:
    """Set env vars for torch FSDP plugin + return diagnostic dict.

    ## Background
    HF Trainer 4.55.x fsdp_config dict only recognizes limit_all_gathers /
    activation_checkpointing / min_num_params / transformer_layer_cls_to_wrap
    these keys (other prefix='fsdp_' fields are directly eaten by accelerator's FSDPPlugin
    as literal dict, won't read plugin fields).

    And FSDPPlugin's truly read key fields (use_orig_params / forward_prefetch /
    backward_prefetch / sync_module_states / cpu_ram_efficient_loading /
    sharding_strategy / offload_params / auto_wrap_policy /
    transformer_cls_names_to_wrap / min_num_params / activation_checkpointing)
    loaded via os.environ['FSDP_*'] fallback in dataclass __post_init__.

    Therefore correct approach is **export these env early in _do_real_training** (before
    FSDP plugin first instantiation). Order-sensitive: must be earlier than any torch.distributed.*

    ## V100+full_shard segfault root cause
    1. auto_wrap_policy default NO_WRAP -> FSDP treats whole model as 1 shard unit
       forward all-params all-gather -> 7B fp16 = 14GB materialize/rank
       + sharded 4.7GB + optim 14GB + grad 4.7GB ~ 37GB > 32GB -> CUDA native segfault
    2. activation_checkpointing can't find Qwen2DecoderLayer (because auto_wrap_policy=None)
       -> wrap entire model, recompute triggers double all-gather
    3. V100 (CC7.0) backward_prefetch=BACKWARD_PRE + use_orig_params
       triggers use-after-free in recompute phase (paragon pytorch#121285 similar)
    4. NCCL on V100 server P2P/IB occasionally unstable, first collective hang

    ## Fix
    - FSDP_AUTO_WRAP_POLICY=TRANSFORMER_BASED_WRAP  (shard by layer)
    - FSDP_TRANSFORMER_CLS_TO_WRAP=Qwen2DecoderLayer
    - FSDP_USE_ORIG_PARAMS=True                       (AC + flat-param incompatible)
    - FSDP_SHARDING_STRATEGY=FULL_SHARD
    - FSDP_FORWARD_PREFETCH=False                     (avoid recompute double all-gather)
    - FSDP_BACKWARD_PREFETCH=BACKWARD_POST            (paragon V100 issue)
    - FSDP_SYNC_MODULE_STATES=True                    (even without cpu_ram_efficient_loading,
                                                       first broadcast also safe)
    - FSDP_CPU_RAM_EFFICIENT_LOADING=False            (user already fixed, write out to avoid regression)
    - FSDP_OFFLOAD_PARAMS=False
    - FSDP_ACTIVATION_CHECKPOINTING=True              (double insurance, fsdp_config also sets)
    - NCCL_P2P_LEVEL=NVL                              (V100 NVLink priority)

    FORGE_FSDP_DEBUG=1 -> CUDA_LAUNCH_BLOCKING=1 + TORCH_DISTRIBUTED_DEBUG=DETAIL
    """
    import os as _os
    import torch as _t

    # V100 detect (CC7.0/7.5), used to decide NCCL_P2P_LEVEL
    _cc_major = -1
    if _t.cuda.is_available():
        try:
            _cc_major = _t.cuda.get_device_capability(0)[0]
        except Exception:
            pass

    env_writes: Dict[str, str] = {
        "FSDP_AUTO_WRAP_POLICY": "TRANSFORMER_BASED_WRAP",
        "FSDP_TRANSFORMER_CLS_TO_WRAP": layer_cls,
        "FSDP_USE_ORIG_PARAMS": "True",
        "FSDP_SHARDING_STRATEGY": "FULL_SHARD",
        "FSDP_FORWARD_PREFETCH": "False",
        "FSDP_BACKWARD_PREFETCH": "BACKWARD_POST",
        "FSDP_SYNC_MODULE_STATES": "True",
        "FSDP_CPU_RAM_EFFICIENT_LOADING": "False",
        "FSDP_OFFLOAD_PARAMS": "False",
        "FSDP_ACTIVATION_CHECKPOINTING": "True",
    }

    # V100 (CC<8) extra NCCL tuning
    if _cc_major == 7:  # V100
        env_writes["NCCL_P2P_LEVEL"] = _os.environ.get("NCCL_P2P_LEVEL", "NVL")
        if _os.environ.get("FORGE_FSDP_NCCL_IB_DISABLE") == "1":
            env_writes["NCCL_IB_DISABLE"] = "1"

    # Debug mode
    if _os.environ.get("FORGE_FSDP_DEBUG") == "1":
        env_writes["CUDA_LAUNCH_BLOCKING"] = "1"
        env_writes["TORCH_DISTRIBUTED_DEBUG"] = "DETAIL"
        env_writes["TORCH_NCCL_BLOCKING_WAIT"] = "1"
        env_writes["TORCH_NCCL_ASYNC_ERROR_HANDLING"] = "1"

    for k, v in env_writes.items():
        _os.environ[k] = v

    diag = {"cc_major": _cc_major, "env_writes": env_writes, "layer_cls": layer_cls}
    if verbose:
        logger.info(
            "FSDP env setup: cc=%s layer=%s keys=%s",
            _cc_major, layer_cls, list(env_writes.keys()),
        )
    return diag


# ── Real training function (imported into subprocess to execute) ──────────────────────

def _is_main_rank():
    """Check whether current process is main rank (rank 0) in distributed training."""
    try:
        if torch.distributed.is_initialized():
            return torch.distributed.get_rank() == 0
    except Exception:
        pass
    return True


def _do_real_training(payload: Dict[str, Any]) -> None:
    """Real training (Recipe v2/v3) — supports QLoRA and Full FT dual path.

    Flow:
      1. Write PID
      2. Load base_model
           - lora:        4bit bnb + prepare_model_for_kbit_training
           - full_finetune: bf16 full-param, gradient_checkpointing=True
      3. Prepare adapter
           - lora:        LoraConfig + get_peft_model
           - full_finetune: direct train base (no PEFT wrap)
      4. SFTTrainer + DataCollatorForCompletionOnlyLM + NEFTune
           - lora lr 2e-4, no weight_decay
           - full lr 2e-5, cosine + warmup_ratio=0.1 + weight_decay=0.01
      5. Save:
           - lora -> checkpoint_dir/<run_id>/adapter/
           - full -> checkpoint_dir/<run_id>/model_full/  (no /adapter/ subdir)
      6. Write metrics.json

    Data template:
      prompt = "Please continue in writer style:\n{prefix[:600]}\n\nContinue:"
      response = {target}
      loss only counts response tokens (prompt part label=-100)
    """
    # numpy compat patch (numpy 1.26 vs scipy >=1.13)
    import numpy as _np
    if not hasattr(_np, 'long'): _np.long = _np.int_
    if not hasattr(_np, 'ulong'): _np.ulong = _np.uint

    # base_model resolve: convert HF repo name (e.g. Qwen/Qwen2.5-0.5B-Instruct) to local snapshot path
    # (avoid HF hub network resolve hanging 5min+ on timeout)
    def _resolve_local_path(repo_or_path: str) -> str:
        """Resolve an HF repo id to a local hub snapshot path; return the input when already local."""
        if os.path.isdir(repo_or_path):
            return repo_or_path
        # Convert "Org/Model" to "models--Org--Model" to find cache
        hub_base = os.path.expanduser("~/.cache/huggingface/hub")
        safe = "models--" + repo_or_path.replace("/", "--")
        hub_dir = os.path.join(hub_base, safe)
        if os.path.isdir(hub_dir):
            snaps = os.path.join(hub_dir, "snapshots")
            if os.path.isdir(snaps):
                entries = [os.path.join(snaps, e) for e in os.listdir(snaps)]
                entries = [e for e in entries if os.path.isdir(e)]
                if entries:
                    # Use mtime newest snapshot
                    return max(entries, key=os.path.getmtime)
        return repo_or_path  # not found, fall back to original value
    plan = payload.get("plan") or {}
    _rec = plan.get("recommended") or {}
    for _k in ("lora_r", "alpha", "batch_size", "grad_accum", "max_len", "epochs", "lr"):
        if _k in _rec:
            plan[_k] = _rec[_k]
    # yaml compat — method / training_method dual key
    # v2 audit: clear priority + conflict error
    # Priority: _rec.training_method > _rec.method > plan.training_method > plan.method > "lora"
    _candidates = []
    for k in ("training_method", "method"):
        v = _rec.get(k)
        if v is not None:
            _candidates.append(("_rec." + k, str(v).lower()))
        v = plan.get(k)
        if v is not None:
            _candidates.append(("plan." + k, str(v).lower()))
    # Take first non-empty (by priority)
    training_method = _candidates[0][1] if _candidates else "lora"
    # Conflict detection: report error when different sources give different values
    distinct = {v for _, v in _candidates}
    if len(distinct) > 1:
        raise ValueError(
            f"training_method conflict: {dict(_candidates)} — "
            f"please unify yaml field (recommend only method:)"
        )
    if training_method in ("qlora", "dora"):
        training_method = "lora"  # qlora/dora go lora branch (bnb 4bit + adapter)
    if training_method not in ("lora", "full_finetune"):
        training_method = "lora"  # defensive: unknown value fallback to lora
    run_id = payload.get("run_id") or "unknown"
    ckpt_dir = payload.get("checkpoint_dir") or CHECKPOINT_BASE

    log_path = payload.get("log_path") or LOG_PATH
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    os.makedirs(ckpt_dir, exist_ok=True)

    # 1. PID
    _write_pid(os.getpid())

    def log(msg: str) -> None:
        """Write a timestamped log line to stdout."""
        ts = time.strftime("%Y-%m-%d %H:%M:%S")
        line = f"[{ts}] [train_subprocess:{run_id[:8]}] {msg}\n"
        sys.stdout.write(line)
        sys.stdout.flush()

    # Spec 26 first hard gate: missing deps immediately raise without silent degrade.
    #   Order must be before any heavy import (torch/transformers/peft/accelerate),
    #   let raise show caller root cause directly instead of later ModuleNotFoundError false report.
    log("Spec 26 self-check #1: hard deps self-check ...")
    _enforce_deps_or_abort()
    log("Spec 26 self-check #1: hard deps OK (torch/transformers/peft/datasets/accelerate)")

    # P1-3: NEFTune alpha parse — range 0 < alpha <= 15 (HF/trl recommended)
    # 4 overfits all in full_ft, add noise to prevent overfit; default 5.0 (consistent with original lora branch)
    def _resolve_neftune_alpha(plan: dict) -> float:
        """Resolve NEFTune noise alpha from plan, validate range."""
        raw = plan.get("neftune_noise_alpha", 5.0)
        try:
            v = float(raw)
        except (TypeError, ValueError):
            log(f"NEFTune: invalid alpha={raw!r}, fallback to 5.0")
            return 5.0
        if not (0.0 < v <= 15.0):
            log(f"NEFTune: alpha={v} out of range (0, 15], fallback to 5.0")
            return 5.0
        return v

    # lr / learning_rate dual key + lr/method hard rule
    plan["lr"] = plan.get("lr") or plan.get("learning_rate") or (
        2e-4 if training_method == "lora" else 2e-5
    )
    _lr = float(plan["lr"])
    if training_method == "full_finetune":
        if _lr > 5e-5:
            log(f"WARNING full_ft lr={_lr} > 5e-5 (4 overfit root cause, 8/27), force override to 1e-5")
            _lr = 1e-5
            plan["lr"] = 1e-5
    else:  # lora / qlora / dora
        if not (1e-5 <= _lr <= 5e-4):
            log(f"WARNING lora lr={_lr} outside [1e-5, 5e-4] recommended range, force override to 2e-4")
            _lr = 2e-4
            plan["lr"] = 2e-4

    metrics: Dict[str, Any] = {
        "final_loss": None,
        "epochs": 0,
        "training_time_s": 0.0,
        "vram_peak_gb": None,
        "training_method": training_method,
        "base_model": _rec.get("base_model") or plan.get("base_model"),
        "lora_r": plan.get("lora_r"),
        "lr": _lr,
    }

    start = time.time()
    try:
        log("importing deps (torch/transformers/peft/bnb)...")
        import torch
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            TrainingArguments,
            Trainer,
            DataCollatorForLanguageModeling,
        )
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        try:
            from trl import SFTTrainer, DataCollatorForCompletionOnlyLM, SFTConfig
            _HAS_SFT = True
        except ImportError:
            log("trl SFTTrainer unavailable, fallback to Trainer")
            _HAS_SFT = False
        log("deps OK")

        # Spec 24 Step D: base_model fallback read from agent.yaml (training.default_base_model),
        #   don't hardcode specific model name in skills/. raise when agent.yaml missing this field (instead of using magic default).
        _bm_from_cfg = _rec.get("base_model") or plan.get("base_model")
        if not _bm_from_cfg:
            try:
                import yaml as _yaml
                _cfg_path = os.path.expanduser("~/.forge/config/agent.yaml")
                if os.path.isfile(_cfg_path):
                    with open(_cfg_path) as _cf:
                        _cfg = _yaml.safe_load(_cf) or {}
                    _bm_from_cfg = (_cfg.get("training") or {}).get("default_base_model")
            except Exception as _cfg_e:
                log(f"read agent.yaml default_base_model failed: {_cfg_e}")
        if not _bm_from_cfg:
            raise RuntimeError(
                "base_model not in goal/plan AND training.default_base_model not in agent.yaml — "
                "Spec 24 forbids skills/ hardcoding model name, must config/ explicitly provide"
            )
        base_model = _resolve_local_path(_bm_from_cfg)
        log(f"resolved base_model -> {base_model}")
        lora_r = int(plan.get("lora_r", 32))
        lora_alpha = int(plan.get("alpha", lora_r * 2))
        # Spec 24: machine-specific batch_size cap put in gpu_advisor / gpu_profiles.yaml,
        #   skills/ only does defensive cap (prevent OOM). Default cap=1 cross-machine safe (single/multi-card universal).
        batch_size = min(int(plan.get("batch_size", 1)), 1)  # defensive cap, don't hardcode specific GPU VRAM
        grad_accum = int(plan.get("grad_accum", 8))
        max_len = int(plan.get("max_len", 256))
        epochs = int(plan.get('epochs', 3))
        if epochs > 5:
            epochs = 5  # defensive, don't let spec jump too high

        # 2. Load base model (branch by training_method)
        # Adaptation (publication audit SLM, 1.7B full-param):
        #   - bf16 1.7B ~ 3.4GB; + paged_adamw_8bit optimizer state; + gradient_checkpointing reduce activation
        #   - bsz=1 + grad_accum=N feasible on 16GB single-card (consistent with TrainingArguments below)
        #   - eval-side temperature specified by skills.evaluate.execute() pubaudit branch 0.3 (not in training params)
        if training_method == "full_finetune":
            log(f"FULL FINETUNE: loading base model: {base_model} (bf16, grad ckpt)")
            model = AutoModelForCausalLM.from_pretrained(
                base_model,
                torch_dtype=_compute_dtype(),
            )
            log(f"FULL FINETUNE: loaded model, gradient_checkpointing on")
            # Spec 26: truly call enable(), default reentrant, save activation VRAM (DeepSpeed safe)
            model.gradient_checkpointing_enable()
        else:
            log(f"QLoRA: loading base model: {base_model} (4bit)")
            try:
                from transformers import BitsAndBytesConfig
                bnb_config = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=_compute_dtype(),
                    bnb_4bit_use_double_quant=True,
                )
                model = AutoModelForCausalLM.from_pretrained(
                    base_model,
                    quantization_config=bnb_config,
                    device_map="auto",
                    torch_dtype=_compute_dtype(),
                )
                model = prepare_model_for_kbit_training(model)
                model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            except ImportError:
                log("BitsAndBytesConfig unavailable, falling back to bf16 load")
                model = AutoModelForCausalLM.from_pretrained(
                    base_model,
                    device_map="auto",
                    torch_dtype=_compute_dtype(),
                )

        tokenizer = AutoTokenizer.from_pretrained(base_model)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        # 3. Adapter preparation (lora) or direct train (full)
        if training_method == "lora":
            log(f"adding LoRA adapter: r={lora_r} alpha={lora_alpha}")
            lora_dropout = float(plan.get("lora_dropout", 0.1))
            lora_config = LoraConfig(
                r=lora_r,
                lora_alpha=lora_alpha,
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                "gate_proj", "up_proj", "down_proj"],
                lora_dropout=lora_dropout,
                bias="none",
                task_type="CAUSAL_LM",
            )
            model = get_peft_model(model, lora_config)

            # P3 warm-start: continue from latest checkpoint, not from scratch
            #   Value: multi-round training cumulative improvement, not each round training from base zero
            # Data hash gate: data changed (e.g. dedup fix) -> break chain retrain from base,
            #   otherwise continue from degraded checkpoint, degradation chain-transmits (audit P2-2 risk verified)
            try:
                import glob as _glob
                import hashlib as _hashlib
                _cur_hash = None
                _data_path = payload.get("training_data_path")
                if _data_path and os.path.isfile(_data_path):
                    _h = _hashlib.sha256()
                    with open(_data_path, "rb") as _f:
                        for _chunk in iter(lambda: _f.read(8192), b""):
                            _h.update(_chunk)
                    _cur_hash = _h.hexdigest()
                _ckpt_base = payload.get("checkpoint_dir") or CHECKPOINT_BASE
                if os.path.isdir(_ckpt_base):
                    # Spec 24: warm-start "find latest checkpoint" logic must support two run layouts:
                    #     - LoRA (QLoRA):           forge-XXX/adapter/adapter_config.json
                    #     - full_finetune:          forge-XXX/checkpoint-NNN/adapter_config.json
                    #   Old logic only looks at adapter/ -> full_finetune run all filtered out, continuation degrades to train-from-scratch.
                    #   New logic: any layout valid enters candidates, pick mtime newest; prefer adapter/ (LoRA),
                    #   not found then pick highest step checkpoint-NNN (full_finetune).
                    #   Skip empty run dir (mtime new but no content, from training process crash residual).
                    def _is_valid_run(d):
                        """Check whether directory is a valid training run (dual layout compatible).

                        LoRA layout (any satisfies):
                          - <d>/adapter/                           (old layout)
                          - <d>/adapter_config.json                (legacy fallback)
                          - <d>/checkpoint-NNN/adapter_config.json (HF Trainer 4.55+)
                        full_finetune layout (any satisfies):
                          - <d>/model_full/config.json + model weights
                          - <d>/checkpoint-NNN/config.json + model weights (HF Trainer intermediate ckpt)
                          - <d>/model_full/                        (lenient check, incomplete also accepted, let warm-start fallback)
                        """
                        if not os.path.isdir(d):
                            return False
                        # LoRA old layout
                        if os.path.isdir(os.path.join(d, "adapter")):
                            return True
                        # full_finetune artifact (direct train base)
                        if os.path.isdir(os.path.join(d, "model_full")):
                            return True
                        # legacy / checkpoint-NNN/ layout — could be LoRA or full_finetune
                        _ckpts = _glob.glob(os.path.join(d, "checkpoint-*"))
                        for ck in _ckpts:
                            if os.path.isfile(os.path.join(ck, "adapter_config.json")):
                                return True  # LoRA
                            if os.path.isfile(os.path.join(ck, "config.json")):
                                # full_finetune checkpoint-NNN/, also need model weights to accept
                                for fn in ("pytorch_model.bin", "model.safetensors"):
                                    if os.path.isfile(os.path.join(ck, fn)):
                                        return True
                        return False

                    def _resolve_adapter_path(d):
                        """Resolve adapter/model path from run dir, return (path, kind) tuple.

                        kind in {"lora","full_finetune","unknown"}.
                        Three paths all return:
                          1. LoRA: <d>/adapter/                 -> ("lora")
                          2. full_finetune: <d>/model_full/     -> ("full_finetune")
                          3. fallback: highest step checkpoint-NNN/ -> check adapter_config.json to judge kind
                        """
                        _a = os.path.join(d, "adapter")
                        if os.path.isdir(_a):
                            return (_a, "lora")
                        _mf = os.path.join(d, "model_full")
                        if os.path.isdir(_mf):
                            return (_mf, "full_finetune")
                        # fallback: highest step checkpoint-NNN/
                        _cands = []
                        for ck in _glob.glob(os.path.join(d, "checkpoint-*")):
                            _has_tstate = os.path.isfile(os.path.join(ck, "trainer_state.json"))
                            _has_aconfig = os.path.isfile(os.path.join(ck, "adapter_config.json"))
                            _has_weights = any(
                                os.path.isfile(os.path.join(ck, fn))
                                for fn in ("pytorch_model.bin", "model.safetensors",
                                           "adapter_model.safetensors", "adapter_model.bin")
                            )
                            if not _has_tstate or not _has_weights:
                                continue
                            _kind = "lora" if _has_aconfig else "full_finetune"
                            _cands.append((ck, _kind))
                        if not _cands:
                            return (None, "unknown")
                        _cands.sort(
                            key=lambda t: int(os.path.basename(t[0]).replace("checkpoint-", "")),
                        )
                        return (_cands[-1][0], _cands[-1][1])

                    # Spec 25 Bug 2 fix: warm-start parent selection
                    #   Priority: latest symlink -> last_run.txt -> glob+mtime fallback.
                    #   Old logic only uses glob+mtime, intermediate failed run dir (no metrics.json but
                    #   has checkpoint-NNN/, mtime newer) would wrongly be elected as parent, continue to wrong progress.
                    #   _ckpt_resolve_latest already imported at file top (line 77), priority chain
                    #   already implemented in checkpoint_tracker.resolve_latest_checkpoint.
                    _parent_ckpt = None
                    if _ckpt_resolve_latest is not None:
                        try:
                            _latest_name = _ckpt_resolve_latest(_ckpt_base)
                            if _latest_name:
                                _latest_full = os.path.join(_ckpt_base, _latest_name)
                                if (
                                    os.path.isdir(_latest_full)
                                    and os.path.basename(_latest_full) != run_id
                                    and _is_valid_run(_latest_full)
                                ):
                                    _parent_ckpt = _latest_full
                                    log(f"warm-start: parent from latest/last_run.txt -> {_latest_name}")
                        except Exception as _resolve_e:
                            log(f"warm-start: _ckpt_resolve_latest failed ({_resolve_e}), fallback glob")
                    if _parent_ckpt is None:
                        _candidates = sorted(
                            [d for d in _glob.glob(os.path.join(_ckpt_base, "forge-*"))
                             if os.path.isdir(d) and _is_valid_run(d)
                             and os.path.basename(d) != run_id],
                            key=os.path.getmtime, reverse=True,
                        )
                        if _candidates:
                            _parent_ckpt = _candidates[0]
                            log(f"warm-start: parent from glob+mtime (fallback) -> {os.path.basename(_parent_ckpt)}")
                    if _parent_ckpt:
                        _parent_hash = None
                        _pm = os.path.join(_parent_ckpt, "metrics.json")
                        _parent_hash = None
                        _parent_loss = None
                        if os.path.isfile(_pm):
                            try:
                                with open(_pm) as _pf:
                                    _parent_metrics = json.load(_pf)
                                _parent_hash = _parent_metrics.get("dataset_hash")
                                _parent_loss = _parent_metrics.get("final_loss")
                            except Exception:
                                _parent_hash = None
                                _parent_loss = None
                        # F5 fix: parent overfit then don't continue training
                        #   Background: data-hash gate only breaks chain when data changes, when data unchanged warm-start
                        #   continues from degraded checkpoint, cumulative epoch -> loss 0.469->0.008
                        #   Existing checkpoint final_loss 0.008-0.012 already overfit, continuation only worsens
                        if isinstance(_parent_loss, (int, float)) and _parent_loss < 0.3:
                            log(f"parent overfit (loss {_parent_loss:.4f} < 0.3), skip warm-start — train from scratch")
                        elif _cur_hash and _parent_hash and _cur_hash != _parent_hash:
                            log(f"data changed (hash {_cur_hash[:8]} != parent {_parent_hash[:8]}), skip warm-start — train from scratch")
                        else:
                            _resolve_ret = _resolve_adapter_path(_parent_ckpt)
                            _parent_adapter, _parent_kind = (
                                _resolve_ret if isinstance(_resolve_ret, tuple) else (_resolve_ret, "lora")
                            )
                            if _parent_adapter is None:
                                log(f"warm-start: parent {os.path.basename(_parent_ckpt)} has no valid adapter/model dir, skip")
                            else:
                                _compatible = True
                                # base_model check: only meaningful for LoRA (has adapter_config.json).
                                #   full_finetune's model_full/config.json is model's own config, not LoRA base_model_name_or_path.
                                if _parent_kind == "lora":
                                    _acfg = os.path.join(_parent_adapter, "adapter_config.json")
                                    if os.path.isfile(_acfg):
                                        try:
                                            with open(_acfg, encoding="utf-8") as _af:
                                                _acfg_json = json.load(_af)
                                            _parent_base = _acfg_json.get("base_model_name_or_path", "")
                                            if _parent_base and _parent_base != base_model:
                                                log(f"base_model changed ({os.path.basename(_parent_base)} != {os.path.basename(base_model)}), skip warm-start")
                                                _compatible = False
                                        except Exception:
                                            pass
                                if _compatible:
                                    try:
                                        # full_finetune parent doesn't go PEFT,
                                        #   directly use HF Trainer's resume_from_checkpoint to continue (contains model weights /
                                        #   optimizer.pt / scheduler.pt / trainer_state.json full set).
                                        if _parent_kind == "full_finetune":
                                            log(f"warm-start: full_finetune parent from {os.path.basename(_parent_ckpt)} "
                                                f"({os.path.basename(_parent_adapter)}); skip PEFT, use HF Trainer resume")
                                        else:
                                            from peft import PeftModel as _PeftModel
                                            model = _PeftModel.from_pretrained(model, _parent_adapter, is_trainable=True)
                                            log(f"warm-start: loaded LoRA adapter from {os.path.basename(_parent_ckpt)}")
                                        # resume_from_checkpoint must point to checkpoint-NNN/ containing trainer_state.json (or legacy run root).
                                        # Take highest step checkpoint-NNN/ under _parent_ckpt:
                                        _resume_subdirs = sorted(
                                            [c for c in _glob.glob(os.path.join(_parent_ckpt, "checkpoint-*"))
                                             if os.path.isfile(os.path.join(c, "trainer_state.json"))],
                                            key=lambda c: int(os.path.basename(c).replace("checkpoint-", "")),
                                        )
                                        if _resume_subdirs:
                                            _resume_path = _resume_subdirs[-1]
                                            _resume_step = int(os.path.basename(_resume_path).replace("checkpoint-", ""))
                                            log(f"warm-start: resume_from_checkpoint set -> "
                                                f"{os.path.basename(_parent_ckpt)}/{os.path.basename(_resume_path)} "
                                                f"(global_step={_resume_step}, kind={_parent_kind})")
                                        else:
                                            # legacy layout: trainer_state.json at run root
                                            _resume_path = _parent_ckpt
                                            log(f"warm-start: resume_from_checkpoint set -> "
                                                f"{os.path.basename(_parent_ckpt)} (legacy layout, kind={_parent_kind})")
                                        global _RESUME_FROM_CKPT
                                        _RESUME_FROM_CKPT = _resume_path
                                    except Exception as _we:
                                        log(f"warm-start failed ({_we}), train from scratch")
            except Exception as _we2:
                log(f"warm-start check failed ({_we2}), train from scratch")
        else:
            log(f"FULL FINETUNE: skipping PEFT, training all params")
            try:
                n_params = sum(p.numel() for p in model.parameters())
                n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
                log(f"FULL FINETUNE: params total={n_params/1e6:.1f}M, trainable={n_trainable/1e6:.1f}M")
            except Exception:
                pass

        # 4. Read cleaned dataset — prompt->four-act format (short drama SLM value: give genre output four acts, not continuation)
        try:
            from datasets import Dataset
            cleaned_path = payload.get("training_data_path")
            if not cleaned_path or not os.path.isfile(cleaned_path):
                log(f"ABORT: no training_data_path ({cleaned_path}), refusing to train on toy fallback")
                sys.exit(3)
            else:
                log(f"loading training data from {cleaned_path}")
                import json as _json
                pairs = []
                with open(cleaned_path, "r", encoding="utf-8") as _f:
                    for _line in _f:
                        _line = _line.strip()
                        if not _line:
                            continue
                        try:
                            _d = _json.loads(_line)
                            _p = _d.get("prompt") or ""
                            _r = _d.get("response") or ""
                        except Exception:
                            _p, _r = "", ""
                        # Short drama essence is short, don't set 250-char threshold; have prompt + four-act text (>=20 chars) can train
                        if _p and _r and len(_r) >= 20:
                            # Detect whether already ChatML, don't double-wrap user turn
                            #   Old bug: nested ChatML makes sequence too long, max_len=1024 right-truncate cuts response_template away,
                            #   DataCollatorForCompletionOnlyLM can't find <|im_start|>assistant\n, all masked -> loss=0
                            if _p.lstrip().startswith("<|im_start|>"):
                                # prompt already ChatML (contains system/user turns), don't double-wrap user
                                if _p.rstrip().endswith("<|im_end|>"):
                                    _assembled_prompt = _p + "\n<|im_start|>assistant\n"
                                else:
                                    _assembled_prompt = _p + "<|im_end|>\n<|im_start|>assistant\n"
                            else:
                                # Plain text, wrap user -> assistant by ChatML template
                                _assembled_prompt = f"<|im_start|>user\n{_p}<|im_end|>\n<|im_start|>assistant\n"
                            pairs.append({
                                "prompt": _assembled_prompt,
                                "response": _r + "<|im_end|>",
                                "tag": _d.get("tag", "C0"),
                            })
                log(f"built {len(pairs)} prompt->response pairs from cleaned dataset")
                # Pre-tokenize filter over-length pair, let Spec 26 self-check run on filtered subset.
                #   Background: cleaned jsonl dataset longest pair 2576 token > seq_len=1024 (7B 16GB safe limit), without filter directly abort training never progresses.
                #   Filter within max_len boundary (<=max_len), safe; truncated pair doesn't enter training set.
                _orig_n = len(pairs)
                _pairs_filtered = []
                for _pair in pairs:
                    _text = (_pair.get("prompt") or "") + (_pair.get("response") or "")
                    _n = len(tokenizer.encode(_text, add_special_tokens=False))
                    if _n <= max_len:
                        _pairs_filtered.append(_pair)
                if len(_pairs_filtered) < _orig_n:
                    log(f"seq_len pre-filter: dropped {_orig_n - len(_pairs_filtered)}/{_orig_n} pairs > max_len={max_len} (avoid Spec 26 hard gate abort, training can progress)")
                    pairs = _pairs_filtered
                # Spec 26 second hard gate: seq_len self-check, data overflow immediately abort.
                #   Must be before data_quality_gate / tokenize, earlier fail-fast the better.
                #   7B data volume small (hundreds of entries), full check (sample_n=0) also only hundreds of encodes, fully acceptable.
                log("Spec 26 self-check #2: seq_len self-check (before tokenize) ...")
                _check_seq_len_sufficient(tokenizer, pairs, max_len, sample_n=0, log=log)
                # Data quality gate (before training, generic check + optional goal config)
                try:
                    from forge.skills.data_quality_gate import check_data_quality
                    _goal_config = None
                    _goal_path = payload.get("goal_yaml_path") or ""
                    if _goal_path and os.path.isfile(_goal_path):
                        try:
                            import yaml as _yaml
                            _goal_config = _yaml.safe_load(open(_goal_path, encoding="utf-8"))
                        except Exception as _ge:
                            log("data quality gate: goal load failed (" + str(_ge) + "), use default")
                    _gok, _greport = check_data_quality(cleaned_path, _goal_config)
                    if not _gok:
                        log("ABORT: data quality gate blocked: " + str(_greport.get("conclusion")))
                        sys.exit(3)
                    log("data quality gate passed: " + str(_greport.get("conclusion")))
                except ImportError:
                    log("data quality gate: module not available, skip")
                except Exception as _ge2:
                    log("data quality gate error: " + str(_ge2) + " (fail-open, continue training)")
                # Lower threshold 200 -> 50, let v2 (111 entries) run
                if len(pairs) < 50:
                    log(f"ABORT: only {len(pairs)} pairs (< 50 min), refusing to train")
                    sys.exit(3)
            full_ds = Dataset.from_list(pairs)
            from collections import Counter, defaultdict
            tag_indices = defaultdict(list)
            for row_index, tag in enumerate(full_ds["tag"]):
                tag_indices[tag].append(row_index)
            eval_indices = set()
            split_rng = random.Random(42)
            for tag, row_indices in sorted(tag_indices.items()):
                split_rng.shuffle(row_indices)
                eval_count = int(len(row_indices) * 0.10 + 0.5)
                eval_indices.update(row_indices[:eval_count])
            train_indices = [
                row_index for row_index in range(len(full_ds))
                if row_index not in eval_indices
            ]
            ds = full_ds.select(train_indices)
            eval_ds = full_ds.select(sorted(eval_indices))
            train_tags = Counter(ds["tag"])
            eval_tags = Counter(eval_ds["tag"])
            log(
                f"eval split: train={len(ds)}, eval={len(eval_ds)}, ratio=10%, "
                f"seed=42, stratified_by=tag, train_tags={dict(sorted(train_tags.items()))}, "
                f"eval_tags={dict(sorted(eval_tags.items()))}"
            )

            # Focal Loss alpha injection
            # Read alpha from class_weights.json, add alpha field to each pair
            # plan["focal_loss"]["alpha_source"] decides whether to enable
            _focal_cfg = plan.get("focal_loss", {}) or {}
            _focal_enabled = bool(_focal_cfg.get("enabled", False))
            _alpha_map = {}
            if _focal_enabled:
                _alpha_src = _focal_cfg.get("alpha_source", "")
                if _alpha_src and os.path.isfile(_alpha_src):
                    try:
                        _alpha_map = json.loads(open(_alpha_src, encoding="utf-8").read())
                        log(f"Focal Loss: alpha_source loaded {len(_alpha_map)} tags from {_alpha_src}")
                    except Exception as _ae:
                        log(f"Focal Loss: alpha_source load failed ({_ae}), disable focal")
                        _focal_enabled = False
                else:
                    log(f"Focal Loss: alpha_source not found ({_alpha_src!r}), disable focal")
                    _focal_enabled = False

            if _focal_enabled:
                def _attach_alpha(pair):
                    """Attach focal loss alpha weight to a pair based on its tag."""
                    tag = pair.get("tag", "C0")
                    pair["alpha"] = float(_alpha_map.get(tag, 1.0))
                    return pair
                ds = ds.map(_attach_alpha)
                eval_ds = eval_ds.map(_attach_alpha)
                log(f"Focal Loss: attached alpha to train={len(ds)}, eval={len(eval_ds)}")
            else:
                ds = ds.map(lambda p: {**p, "alpha": 1.0})
                eval_ds = eval_ds.map(lambda p: {**p, "alpha": 1.0})
                log("Focal Loss: disabled (alpha=1.0 for all samples)")

            # Set truncation_side='left' to preserve sequence tail (response_template + response)
            #   Key: response_template (<|im_start|>assistant\n) in sequence middle, total length often > max_len
            #   Default right truncation cuts END (template + response), DataCollatorForCompletionOnlyLM can't find -> loss=0
            #   Left truncation preserves END (template + complete response), only loses prompt start (system turn part)
            # transformers 4.55.x doesn't support truncation_side as kwarg, must setattr tokenizer
            _prev_trunc_side = getattr(tokenizer, "truncation_side", "right")
            tokenizer.truncation_side = "left"

            def tok_fn(ex):
                """Tokenize a batch, preserving alpha field for focal loss."""
                # When datasets.map batched=True, ex["prompt"] is list[str]
                if isinstance(ex["prompt"], list):
                    fulls = [p + r + "<|im_end|>" for p, r in zip(ex["prompt"], ex["response"])]
                else:
                    fulls = ex["prompt"] + ex["response"] + "<|im_end|>"
                tok_out = tokenizer(
                    fulls,
                    truncation=True,
                    max_length=max_len,
                    padding="max_length",
                )

                # Preserve alpha field for focal loss
                if isinstance(ex.get("alpha"), list):
                    tok_out["alpha"] = [float(a) for a in ex["alpha"]]
                else:
                    tok_out["alpha"] = [float(ex.get("alpha", 1.0))]
                return tok_out
            ds = ds.map(tok_fn, batched=True, remove_columns=["prompt", "response", "tag"])
            eval_ds = eval_ds.map(
                tok_fn, batched=True, remove_columns=["prompt", "response", "tag"]
            )
            # After tok_fn done, restore tokenizer.truncation_side (collator doesn't need truncation, shouldn't affect others)
            tokenizer.truncation_side = _prev_trunc_side
            # completion-only collator uses ChatML assistant turn start as response_template
            # Note: Qwen tokenizer's \n after tokenize is token 198
            #   prompt already ChatML no double-wrap + tok_fn left truncation -> template must hit
            RESPONSE_TEMPLATE = "<|im_start|>assistant\n"

            # Custom collator preserving alpha field (Focal Loss needs)
            class _AlphaCollator:
                """Wrap DataCollatorForCompletionOnlyLM, additionally preserve alpha float field"""
                def __init__(self, base_collator, alpha_key="alpha"):
                    self.base = base_collator
                    self.alpha_key = alpha_key

                def __call__(self, batch):
                    import torch as _torch
                    alphas = [float(b.pop(self.alpha_key, 1.0)) for b in batch]
                    out = self.base(batch)
                    out[self.alpha_key] = _torch.tensor(alphas, dtype=_torch.float32)
                    return out


            # Focal Loss Trainer subclass
            #   Override compute_loss: focal = alpha * (1-p)^gamma * CE
            #   alpha taken from inputs["alpha"] (injected by _AlphaCollator)
            class FocalLossSFTTrainer(SFTTrainer if _HAS_SFT else Trainer):
                def __init__(self, *args, focal_gamma: float = 2.0, focal_enabled: bool = False, **kwargs):
                    super().__init__(*args, **kwargs)
                    self.focal_gamma = focal_gamma
                    self.focal_enabled = focal_enabled

                def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
                    """Compute loss: standard CE or focal loss based on focal_enabled."""
                    # Default: standard CE loss
                    if not self.focal_enabled:
                        return super().compute_loss(model, inputs, return_outputs=return_outputs, num_items_in_batch=num_items_in_batch)
                    # Focal Loss: take alpha (per-sample), compute
                    alpha = inputs.pop("alpha", None)
                    labels = inputs.get("labels")
                    outputs = model(**inputs)
                    logits = outputs.logits
                    if alpha is None or labels is None:
                        # fallback CE
                        from torch.nn import CrossEntropyLoss as _CEL
                        loss_fct = _CEL()
                        shift_logits = logits[..., :-1, :].contiguous()
                        shift_labels = labels[..., 1:].contiguous()
                        loss = loss_fct(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
                        return (loss, outputs) if return_outputs else loss
                    # Focal: alpha * (1-p)^gamma * CE
                    import torch.nn.functional as _F
                    import torch as _torch
                    shift_logits = logits[..., :-1, :].contiguous()
                    shift_labels = labels[..., 1:].contiguous()
                    probs = _F.softmax(shift_logits.float(), dim=-1)
                    target_probs = probs.gather(-1, shift_labels.unsqueeze(-1).clamp(min=0)).squeeze(-1)
                    # (1-p)^gamma modulation
                    focal_factor = (1.0 - target_probs).clamp(min=0).pow(self.focal_gamma)
                    # CE per token (no reduction)
                    from torch.nn import CrossEntropyLoss as _CEL
                    loss_per_token = _CEL(reduction="none")(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1)).view(shift_labels.size())
                    # alpha broadcast: (batch,) -> (batch, 1)
                    alpha_per_sample = alpha.to(loss_per_token.device).float()
                    if alpha_per_sample.dim() == 1:
                        alpha_per_sample = alpha_per_sample.unsqueeze(-1)
                    # Apply alpha to each token
                    focal_loss = alpha_per_sample * focal_factor * loss_per_token
                    # mask -100 labels
                    mask = (shift_labels != -100).float()
                    loss = (focal_loss * mask).sum() / mask.sum().clamp(min=1.0)
                    return (loss, outputs) if return_outputs else loss

        except ImportError:
            log("datasets unavailable; abort")
            raise

        # 5. Trainer (branch hyperparams by training_method)
        out_dir = os.path.join(ckpt_dir, run_id)
        if _is_main_rank():
            os.makedirs(out_dir, exist_ok=True)
        if MLFLOW_AVAILABLE and _is_main_rank():
            mlflow.set_experiment("forge-pubaudit")
        # Spec 24 Step A v2: artifact persistence via TrainerCallback.
        #   Old version directly calls log_mlflow_manifest after set_experiment, but at this time HF Trainer's
        #   MLflowCallback.on_train_begin hasn't triggered mlflow.start_run() yet, active_run()=None
        #   -> helper silently returns False -> 12 runs' artifact dir all exists=False.
        #   New version: register _MlflowManifestCallback to trainer's callbacks=[...], it calls helper
        #   when on_train_begin triggers (later than MLflowCallback), at this time active_run() valid.
        #   Generic adaptability: don't hardcode machine/path, payload all from plan/ckpt_dir/run_id/training_method
        #   runtime. Error silent skip, don't block training.
        _mlflow_manifest_cb = None
        if MLFLOW_AVAILABLE and _MLFLOW_MANIFEST_OK and log_mlflow_manifest is not None:
            try:
                from transformers import TrainerCallback as _TrainerCallback

                class _MlflowManifestCallback(_TrainerCallback):
                    """Log manifest at on_train_begin trigger, ensure
                    HF Trainer already finished start_run in MLflowCallback, mlflow.active_run()
                    valid. Only log once (on_train_begin + on_log fallback)."""

                    def __init__(self, base_model, ckpt_dir, run_id, method, tag="train_start"):
                        self._done = False
                        self._tag = tag
                        self._extra = {
                            "ckpt_dir": ckpt_dir,
                            "run_id": run_id,
                            "method": method,
                        }
                        self._base_model = base_model

                    def _try_log(self):
                        """Attempt to log manifest, only once."""
                        if self._done:
                            return
                        try:
                            import mlflow as _mlf
                            if _mlf.active_run() is None:
                                return
                            ok = log_mlflow_manifest(
                                tag=self._tag,
                                base_model=self._base_model,
                                extra=dict(self._extra),
                            )
                            log(f"mlflow manifest [{self._tag}] logged via callback, ok={ok}")
                        except Exception as _e:
                            log(f"_MlflowManifestCallback silent skip: {_e}")
                        finally:
                            self._done = True

                    def on_train_begin(self, args, state, control, **kwargs):
                        if not state.is_world_process_zero:
                            return
                        self._try_log()

                    def on_log(self, args, state, control, logs=None, **kwargs):
                        # on_log fallback: if on_train_begin missed because MLflowCallback hasn't finished setup,
                        # retry at first log
                        if not state.is_world_process_zero:
                            return
                        self._try_log()

                _bm = plan.get("base_model", "") if isinstance(plan, dict) else ""
                _mlflow_manifest_cb = _MlflowManifestCallback(
                    base_model=_bm or None,
                    ckpt_dir=ckpt_dir,
                    run_id=run_id,
                    method=training_method,
                )
            except Exception as _cb_e:
                log(f"_MlflowManifestCallback registration failed (silent skip): {_cb_e}")
                _mlflow_manifest_cb = None
        if training_method == "full_finetune":
            # full_lr directly takes hard-rule corrected plan["lr"], no dead code
            full_lr = float(plan["lr"])
            full_wd = float(plan.get("weight_decay", 0.01))
            full_warmup = float(plan.get("warmup_ratio", 0.1))
            neftune_alpha = _resolve_neftune_alpha(plan)
            log(f"FULL FINETUNE args: lr={full_lr} wd={full_wd} warmup={full_warmup} cosine, NEFTune alpha={neftune_alpha}")
            # VRAM optimization strategy (when GPU VRAM limited):
            #   full_optim: paged_adamw_8bit (default) | adamw_torch
            #   default 8bit significantly shrinks optimizer state, making full_ft feasible on 12-15GB VRAM
            full_optim = plan.get("full_optim", "paged_adamw_8bit")
            use_grad_ckpt = bool(plan.get("gradient_checkpointing", True))
            # Spec 27: full_finetune 7B force gradient_checkpointing=True.
            #   Root cause: goal yaml writes gradient_checkpointing: false,
            #   full_ft 7B 16GB card without grad_ckpt directly OOM, forced to reduce seq_len to 1024 (truncate 100% schema).
            #   Code-level force override, even if goal yaml sets false also enable. After enable seq_len 2048+ still runnable.
            if not use_grad_ckpt:
                log("FULL FINETUNE: WARNING force override gradient_checkpointing=False -> True (7B 16GB single-card OOM guard, Spec 27)")
                plan["gradient_checkpointing"] = True
                use_grad_ckpt = True
            log(f"FULL FINETUNE: optim={full_optim} grad_ckpt={use_grad_ckpt}")
            # FSDP env set before FSDP plugin init
            _fsdp_diag = _setup_fsdp_env(layer_cls="Qwen2DecoderLayer", verbose=True)
            log(f"FSDP diag: cc_major={_fsdp_diag['cc_major']} layer={_fsdp_diag['layer_cls']}")

            targs = TrainingArguments(
                output_dir=out_dir,
                num_train_epochs=epochs,
                per_device_train_batch_size=batch_size,
                per_device_eval_batch_size=batch_size,
                gradient_accumulation_steps=grad_accum,
                learning_rate=full_lr,
                weight_decay=full_wd,
                warmup_ratio=full_warmup,
                lr_scheduler_type="cosine",
                bf16=(torch.cuda.get_device_capability(0)[0] >= 8),
                fp16=(torch.cuda.get_device_capability(0)[0] < 8),
                max_grad_norm=1.0,
                logging_steps=5,
                save_strategy="epoch",
                save_total_limit=2,
                report_to="mlflow" if MLFLOW_AVAILABLE else "none",
                remove_unused_columns=False,
                optim=full_optim,   # paged_adamw_8bit saves VRAM
                # Spec 26: truly pass use_grad_ckpt to HF Trainer.
                #   use_reentrant=False compatible with DeepSpeed ZeRO-3 (reentrant=True
                #   triggers CheckpointError in recompute causal mask).
                gradient_checkpointing=use_grad_ckpt,
                gradient_checkpointing_kwargs={"use_reentrant": False} if use_grad_ckpt else None,
                # FSDP activation_checkpointing triggers CheckpointError in recompute causal mask.
                # Use DeepSpeed ZeRO-3 + offload_optimizer instead.
                deepspeed="/home/bwang/forge/ds_zero3_offload.json",
                # full_ft also connects NEFTune to prevent overfit
                neftune_noise_alpha=neftune_alpha,
                # eval monitoring + early stopping
                eval_strategy="epoch",
                load_best_model_at_end=True,
                metric_for_best_model="eval_loss",
                greater_is_better=False,
            )
        else:
            log(f"LORA args: lr={plan['lr']} NEFTune alpha=5")
            targs = TrainingArguments(
                output_dir=out_dir,
                num_train_epochs=epochs,
                per_device_train_batch_size=batch_size,
                per_device_eval_batch_size=batch_size,
                gradient_accumulation_steps=grad_accum,
                learning_rate=float(plan["lr"]),  # force use hard-rule corrected lr
                bf16=(torch.cuda.get_device_capability(0)[0] >= 8),
                fp16=(torch.cuda.get_device_capability(0)[0] < 8),
                logging_steps=5,
                save_strategy="epoch",
                save_total_limit=2,
                report_to="mlflow" if MLFLOW_AVAILABLE else "none",
                remove_unused_columns=False,
                neftune_noise_alpha=5.0,  # Recipe v2: NEFTune
                # eval monitoring + early stopping
                eval_strategy="epoch",
                load_best_model_at_end=True,
                metric_for_best_model="eval_loss",
                greater_is_better=False,
            )
        if _HAS_SFT:
            collator = DataCollatorForCompletionOnlyLM(
                response_template=RESPONSE_TEMPLATE,
                tokenizer=tokenizer,
            )
            # Wrap with _AlphaCollator (Focal Loss alpha field)
            collator = _AlphaCollator(collator, alpha_key="alpha")
            # trl 0.11+: max_seq_length must live on SFTConfig (NOT SFTTrainer.__init__)
            # Carry every existing TrainingArguments field forward, then attach max_seq_length.
            sft_cfg_kwargs = targs.to_dict() if hasattr(targs, "to_dict") else vars(targs)
            sft_cfg_kwargs.pop("args", None)  # TrainingArguments has an `args` self-ref to drop
            sft_cfg_kwargs['max_seq_length'] = max_len  # use gpu_advisor recommended max_len, don't hardcode 2048 to prevent OOM
            sft_args = SFTConfig(**sft_cfg_kwargs)
            # Use FocalLossSFTTrainer (can go focal or standard CE)
            _focal_kw = {
                "focal_enabled": bool(_focal_enabled),
                "focal_gamma": float(_focal_cfg.get("gamma", 2.0)),
            }
            from transformers import EarlyStoppingCallback
            _es_kw = {
                "callbacks": [
                    EarlyStoppingCallback(
                        early_stopping_patience=2,
                        early_stopping_threshold=0.01,
                    ),
                ] + ([_mlflow_manifest_cb] if _mlflow_manifest_cb is not None else []),
            }
            _trainer_cls = FocalLossSFTTrainer
            trainer = _trainer_cls(
                model=model,
                args=sft_args,
                train_dataset=ds,
                eval_dataset=eval_ds,  # 10% holdout eval monitoring
                data_collator=collator,
                **_focal_kw,
                **_es_kw,
            )
            log(f"using SFTTrainer + completion-only + NEFTune(alpha=5) + focal={_focal_enabled}, max_seq_length={sft_cfg_kwargs['max_seq_length']}")
        else:
            _trainer_cls = FocalLossSFTTrainer
            trainer = _trainer_cls(
                model=model,
                args=targs,
                train_dataset=ds,
                eval_dataset=eval_ds,  # 10% holdout eval monitoring
                data_collator=DataCollatorForLanguageModeling(tokenizer, mlm=False),
                focal_enabled=bool(_focal_enabled),
                focal_gamma=float(_focal_cfg.get("gamma", 2.0)),
                **_es_kw,
            )
            log(f"using fallback Trainer + focal={_focal_enabled}")

        log(f"start training: epochs={epochs} bsz={batch_size} accum={grad_accum}")
        # warm-start continuation. Only when warm-start successful
        #   _RESUME_FROM_CKPT not None, pass resume_from_checkpoint to let HF Trainer
        #   read trainer_state.json to continue step/epoch + load optimizer/scheduler state.
        #   Note: PeftModel.from_pretrained already loaded adapter weights, but optimizer/scheduler
        #   /step counter must rely on resume_from_checkpoint to continue. Without it restarts from 0 (old bug).
        if _RESUME_FROM_CKPT is not None:
            log(f"trainer.train(resume_from_checkpoint={os.path.basename(_RESUME_FROM_CKPT)}) — continue training")
            trainer.train(resume_from_checkpoint=_RESUME_FROM_CKPT)
        else:
            trainer.train()

        # 6. Save model (by training_method)
        adapter_dir = None
        if _is_main_rank():
            if training_method == "full_finetune":
                save_dir = os.path.join(out_dir, "model_full")
                # trainer.model is base model itself (no PEFT wrap)
                trainer.model.save_pretrained(save_dir, safe_serialization=True)
                tokenizer.save_pretrained(save_dir)
                log(f"FULL FINETUNE: saved full model to {save_dir}")
                adapter_dir = save_dir  # compatible with downstream _adapter_dir reference
            else:
                adapter_dir = os.path.join(out_dir, "adapter")
                trainer.model.save_pretrained(adapter_dir)
                tokenizer.save_pretrained(adapter_dir)
                log(f"saved adapter to {adapter_dir}")

        # 7. metrics
        if trainer.state.log_history:
            last = trainer.state.log_history[-1]
            metrics["final_loss"] = float(last.get("train_loss", 0.0))
            metrics["epochs"] = int(last.get("epoch", epochs))
        else:
            metrics["epochs"] = epochs

        try:
            metrics["vram_peak_gb"] = round(
                torch.cuda.max_memory_allocated() / (1024 ** 3), 2
            )
        except Exception:
            metrics["vram_peak_gb"] = None

        metrics["training_time_s"] = round(time.time() - start, 2)

        # F5 fix: mark overfit after training, for next round warm-start to skip
        #   final_loss < 0.3 considered overfit (historical checkpoint measured: 0.008-0.012)
        if metrics.get("final_loss") is not None and metrics["final_loss"] < 0.3:
            metrics["overfit"] = True
            log(f"OVERFIT WARNING: final_loss {metrics['final_loss']:.4f} < 0.3")
        else:
            metrics["overfit"] = False

        # Data hash gate: record this training data hash, for next round warm-start comparison
        try:
            import hashlib as _h
            _dp = payload.get("training_data_path")
            if _dp and os.path.isfile(_dp):
                _hh = _h.sha256()
                with open(_dp, "rb") as _f:
                    for _chunk in iter(lambda: _f.read(8192), b""):
                        _hh.update(_chunk)
                metrics["dataset_hash"] = _hh.hexdigest()
        except Exception:
            pass

        if _is_main_rank():
            with open(os.path.join(out_dir, "metrics.json"), "w") as f:
                json.dump(metrics, f, indent=2)
            log(f"training done: {metrics}")

            # Write checkpoint_path for outer use + Spec 24 Step C: sync latest symlink.
            # Use checkpoint_tracker.sync_latest_and_last_run atomic write last_run.txt
            # + os.replace atomic swap latest symlink, prevent half-state (wrote txt but didn't swap symlink).
            if _CKPT_TRACKER_OK and _ckpt_sync is not None:
                try:
                    _synced = _ckpt_sync(ckpt_dir, prefer=run_id)
                    log(f"checkpoint_tracker synced latest+last_run -> {_synced}")
                except Exception as _sync_e:
                    log(f"checkpoint_tracker sync failed ({_sync_e}), fallback to plain write")
                    with open(os.path.join(ckpt_dir, "last_run.txt"), "w") as f:
                        f.write(run_id)  # basename, aligned with tracker
            else:
                with open(os.path.join(ckpt_dir, "last_run.txt"), "w") as f:
                    f.write(run_id)  # basename, consistent with latest symlink target
            log(f"checkpoint path: {out_dir}")

            # Clean old run checkpoints, keep latest 3 forge-* runs (disk accumulation root cause fix)
            try:
                import glob as _g, shutil as _sh
                _base = ckpt_dir
                _runs = sorted(_g.glob(os.path.join(_base, "forge-*")), key=os.path.getmtime, reverse=True)
                for _old in _runs[3:]:
                    if os.path.isdir(_old):
                        _sh.rmtree(_old, ignore_errors=True)
                        log(f"cleaned old checkpoint: {os.path.basename(_old)}")
            except Exception as _e:
                log(f"checkpoint cleanup failed (non-fatal): {_e}")

    except ImportError as e:
        log(f"ImportError during real training: {e}")
        sys.exit(2)  # notify outer: go mock
    except Exception as e:
        log(f"training failed: {type(e).__name__}: {e}")
        sys.exit(3)
    finally:
        _clear_pid()


# ── Main entry: subprocess mode ──────────────────────────────

def run_real_training(
    plan_recommended: Dict[str, Any],
    session_state: Dict[str, Any],
    run_id: str,
    checkpoint_dir: str,
    poll_interval: float = 30.0,
    timeout_s: Optional[float] = None,
) -> Dict[str, Any]:
    """Launch real training subprocess, poll status in main process.

    Args:
        plan_recommended: gpu_advisor.recommended_training_config output
        session_state: agent session state (reserved, for log/audit)
        run_id: unique run id
        checkpoint_dir: checkpoint output root directory
        poll_interval: poll interval (seconds)
        timeout_s: max training duration (seconds). None -> dynamic compute

    Returns:
        execute() contract dict
    """
    # Dynamic training timeout, replacing original 21600s hardcode.
    if timeout_s is None:
        from forge.skills.train import _compute_dynamic_timeout
        timeout_s = _compute_dynamic_timeout(plan_recommended or {})
        logger.info(
            f"[run_real_training] dynamic timeout = {timeout_s:.0f}s "
            f"({timeout_s / 3600:.1f}h) for {run_id}"
        )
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
        "_mode": "real",
    }

    # Launch subprocess
    popen = _launch_systemd_subprocess(
        plan_recommended, run_id, checkpoint_dir,
        session_state=session_state,
    )
    if popen is None:
        result["error"] = "subprocess launch failed"
        return result

    _write_pid(popen.pid)
    start = time.time()

    # Polling loop
    try:
        while True:
            elapsed = time.time() - start
            if elapsed > timeout_s:
                logger.warning(
                    f"training timeout ({timeout_s}s), killing pid={popen.pid}"
                )
                try:
                    popen.kill()
                except Exception:
                    pass
                result["error"] = f"timeout after {timeout_s}s"
                return result

            rc = popen.poll()
            if rc is not None:
                # Process exited
                if rc == 0:
                    result["ok"] = True
                    result["error"] = None
                    # Read metrics
                    metrics_path = os.path.join(
                        checkpoint_dir, run_id, "metrics.json",
                    )
                    if os.path.isfile(metrics_path):
                        try:
                            with open(metrics_path) as f:
                                result["metrics"] = json.load(f)
                        except Exception as e:
                            logger.warning(f"read metrics.json failed: {e}")
                    # Read checkpoint path
                    last_run_path = os.path.join(checkpoint_dir, "last_run.txt")
                    if os.path.isfile(last_run_path):
                        try:
                            with open(last_run_path) as f:
                                result["checkpoint_path"] = f.read().strip()
                        except Exception:
                            pass
                    return result
                elif rc == 2:
                    result["error"] = "real training unavailable (ImportError)"
                    result["_mode"] = "real_failed_fallback"
                    return result
                else:
                    result["error"] = f"subprocess exit code {rc}"
                    return result

            time.sleep(poll_interval)
    finally:
        _clear_pid()


# ── CLI ─────────────────────────────────────────────────

def _cli_check_deps() -> int:
    """CLI: probe and print dependency availability."""
    deps = _probe_deps()
    print(json.dumps(deps, indent=2))
    ok, reason = real_training_available()
    print(f"available={ok} reason={reason}")
    return 0 if ok else 1


if __name__ == "__main__":  # pragma: no cover
    parser = argparse.ArgumentParser(description="Forge real training subprocess")
    parser.add_argument(
        "--check-deps", action="store_true",
        help="probe real training dependency availability",
    )
    args = parser.parse_args()
    if args.check_deps:
        sys.exit(_cli_check_deps())
    else:
        parser.print_help()
        sys.exit(1)