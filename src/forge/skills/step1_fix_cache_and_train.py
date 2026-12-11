"""step1_fix_cache_and_train.py

Model path fix + 50-step PoC training (run on fdetext01 via codex)

3 things:
1. symlink modelscope actual path to transformers default hub/ path
2. set env vars (HF_HUB_OFFLINE=1 + endpoint fallback)
3. directly call _do_real_training to run 50 steps
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, "/home/bwang/.forge")

# ============================================================
# STEP 1: probe + symlink
# ============================================================

hub_root = Path(os.path.expanduser("~/.cache/huggingface/hub"))


def find_modelscope_path(repo_id: str) -> Path | None:
    """modelscope writes to hub/models/<owner>--<name>/snapshots/<rev>/, probe actual owner."""
    candidates = []
    if hub_root.exists():
        for d in hub_root.iterdir():
            if not d.is_dir():
                continue
            n = d.name
            # Form 1: models--<owner>--<name> (HF transformers default)
            # Form 2: <owner>--<name> (modelscope actual write)
            m = re.match(r"(?:models--)?([^-]+)--([^-]+(?:--[^-]+)*)", n)
            if not m:
                continue
            owner, name = m.group(1), m.group(2)
            full = f"{owner}/{name}"
            if full.lower() == repo_id.lower():
                candidates.append(d)
    if not candidates:
        return None
    return candidates[0]


def setup_symlinks(repo_id: str) -> bool:
    """Build hub directory chain: <root>/models--<owner>--<name>/snapshots/main/ -> actual snapshot dir."""
    parts = repo_id.split("/")
    owner, name = parts[0], parts[1]
    canonical = hub_root / f"models--{owner}--{name}"
    canonical.mkdir(parents=True, exist_ok=True)
    found = find_modelscope_path(repo_id)
    if not found:
        print(f"[fix] FAIL: cannot find {repo_id} under hub")
        return False
    print(f"[fix] found actual download path: {found}")

    # Check actual snapshots
    actual_snapshots = found / "snapshots"
    if not actual_snapshots.exists():
        print(f"[fix] {actual_snapshots} does not exist")
        return False

    snap_dirs = [d for d in actual_snapshots.iterdir() if d.is_dir()]
    if not snap_dirs:
        print(f"[fix] {actual_snapshots} has no snapshot dir")
        return False
    actual_rev = snap_dirs[0]  # usually master
    print(f"[fix] actual snapshot: {actual_rev.name}")

    # Build snapshots/main symlink under canonical
    target_snapshots = canonical / "snapshots"
    target_snapshots.mkdir(parents=True, exist_ok=True)
    main_link = target_snapshots / "main"
    if main_link.is_symlink() or main_link.exists():
        if main_link.is_symlink():
            main_link.unlink()
        elif main_link.is_dir():
            shutil.rmtree(main_link)
        else:
            main_link.unlink()
    # Use absolute path symlink (relative paths would break)
    main_link.symlink_to(f"/{actual_rev}")
    print(f"[fix] symlinked {main_link} -> /{actual_rev}")

    # Verify
    cfg = main_link / "config.json"
    if cfg.is_file():
        print(f"[fix] ✅ config.json readable")
        return True
    print(f"[fix] FAIL: {cfg} does not exist")
    return False


print("=" * 60)
print("STEP 1: fix HF hub cache symlink")
print("=" * 60)
ok_15b = setup_symlinks("Qwen/Qwen2.5-1.5B")
ok_17b = setup_symlinks("Qwen/Qwen3-1.7B-Base")

# ============================================================
# STEP 2: env vars (offline + mirror fallback)
# ============================================================

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["HUGGINGFACE_HUB_ENDPOINT"] = "https://hf-mirror.com"
os.environ["HUGGING_FACE_HUB_TOKEN"] = ""
os.environ["FORGE_TRAINING_DATA"] = "/home/bwang/.forge/data/training/cleaned/zhongxuanbu_pubaudit_v1.jsonl"

print("\n" + "=" * 60)
print("STEP 2: env vars set")
print("=" * 60)
print(f"HF_HUB_OFFLINE=1")
print(f"TRANSFORMERS_OFFLINE=1")
print(f"HF_ENDPOINT={os.environ['HF_ENDPOINT']}")
print(f"FORGE_TRAINING_DATA={os.environ['FORGE_TRAINING_DATA']}")

# ============================================================
# STEP 3: test loading
# ============================================================

from transformers import AutoConfig
import json

print("\n" + "=" * 60)
print("STEP 3: test AutoConfig.from_pretrained")
print("=" * 60)

config_path = "Qwen/Qwen2.5-1.5B"
try:
    cfg = AutoConfig.from_pretrained(config_path)
    print(f"[OK] {config_path}: model_type={cfg.model_type}, hidden_size={cfg.hidden_size}")
except Exception as e:
    print(f"[FAIL] {config_path}: {type(e).__name__}: {e}")

# ============================================================
# STEP 4: run 50-step training
# ============================================================

print("\n" + "=" * 60)
print("STEP 4: 50-step PoC training")
print("=" * 60)

# Release ollama VRAM
subprocess.run(["ollama", "stop", "qwen3:8b-64k"], capture_output=True, timeout=30)
subprocess.run(["ollama", "stop", "qwen3:14b-64k"], capture_output=True, timeout=30)
print("[step4] ollama stopped")

from forge.skills._train_subprocess import _do_real_training  # noqa: E402

# Use real path, don't let AutoModel re-resolve
canonical_path = "/home/bwang/.cache/huggingface/hub/models--Qwen--Qwen2.5-1.5B/snapshots/main"
print(f"[step4] base_model path: {canonical_path}")

plan = {
    "base_model": canonical_path,  # use absolute path, skip HF remote resolution
    "training_method": "full_finetune",
    "training": {
        "epochs": 1,
        "batch_size": 1,
        "grad_accum": 4,
        "seq_len": 512,
        "learning_rate": 1e-5,
        "max_steps": 50,
    },
    "quantization_bits": 4,
    "gradient_checkpointing": True,
    "warmup_steps": 5,
}

run_id = "poc-v2-fix-" + time.strftime("%H%M%S")
state = {"training_data_path": os.environ["FORGE_TRAINING_DATA"]}

print(f"[start] run_id={run_id}")
t0 = time.time()

try:
    _do_real_training({
        "plan": plan,
        "run_id": run_id,
        "checkpoint_dir": "/home/bwang/.forge/checkpoints",
        "log_path": "/tmp/train_v2.log",
        "training_data_path": state["training_data_path"],
    })
    print(f"\n[done] ✅ elapsed {time.time()-t0:.1f}s")
except SystemExit as e:
    print(f"\n[abort] SystemExit code={e.code}: {e}")
except Exception as e:
    print(f"\n[error] {type(e).__name__}: {e}")
    import traceback
    traceback.print_exc()