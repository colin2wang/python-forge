"""fix_hf_cache_and_train.py — fix HF cache path + offline mode + re-run PoC training

3 things:
1. symlink modelscope-downloaded model directory to transformers default hub/ path (already there, but ensure snapshot/main -> symlink target correct)
2. set HF_HUB_OFFLINE=1 to force offline, don't go to huggingface.co
3. specify base_model actual path (avoid AutoModel re-pulling)
4. run 50-step Qwen2.5-1.5B full-finetune PoC

Write-back: ~/.forge/skills/fix_hf_cache_and_train.py
Usage: cd ~/.forge && python skills/fix_hf_cache_and_train.py
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

# === 1. fix HF cache ===
# modelscope downloads to: ~/.cache/huggingface/hub/models--Qwen--Qwen2.5-1.5B/snapshots/<commit>/
# transformers expects: ~/.cache/huggingface/hub/models--Qwen--Qwen2.5-1.5B/snapshots/main/ (same as hub repo)
hub_root = Path(os.path.expanduser("~/.cache/huggingface/hub"))
target_dir = hub_root / "models--Qwen--Qwen2.5-1.5B"

snapshots_dir = target_dir / "snapshots"
if snapshots_dir.exists():
    real_snaps = [d for d in snapshots_dir.iterdir() if d.is_dir() and d.name != "main"]
    if real_snaps:
        real_snap = real_snaps[0]
        main_link = snapshots_dir / "main"
        if main_link.is_symlink():
            main_link.unlink()
        if main_link.exists():
            shutil.rmtree(str(main_link))
        main_link.symlink_to(f"/home/bwang/{real_snap.relative_to(Path('/home/bwang'))}")
        print(f"[fix] symlinked snapshots/main -> {real_snap.name}", flush=True)

# === 2. set env vars ===
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["HUGGINGFACE_HUB_ENDPOINT"] = "https://hf-mirror.com"
os.environ["FORGE_TRAINING_DATA"] = "/home/bwang/.forge/data/training/cleaned/zhongxuanbu_pubaudit_v1.jsonl"

print(f"[env] HF_HUB_OFFLINE=1 + TRANSFORMERS_OFFLINE=1", flush=True)
print(f"[env] HF_ENDPOINT -> hf-mirror.com (fallback)", flush=True)

# === 3. verify cache ===
import json
cfg_path = target_dir / "snapshots" / "main" / "config.json"
if cfg_path.is_file():
    cfg = json.loads(cfg_path.read_text())
    print(f"[verify] config.json visible, model_type={cfg.get('model_type')}, hidden_size={cfg.get('hidden_size')}", flush=True)
else:
    print(f"[verify] FAIL: {cfg_path} does not exist", flush=True)
    sys.exit(1)

# === 4. run training (50-step PoC) ===
sys.path.insert(0, "/home/bwang/.forge")
from forge.skills._train_subprocess import _do_real_training  # noqa: E402

plan = {
    "base_model": "Qwen/Qwen2.5-1.5B",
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

state = {"training_data_path": os.environ["FORGE_TRAINING_DATA"]}

run_id = "poc-fix-hf-" + time.strftime("%H%M%S")
print(f"[start] run_id={run_id}", flush=True)
t0 = time.time()

try:
    _do_real_training({
        "plan": plan,
        "run_id": run_id,
        "checkpoint_dir": "/home/bwang/.forge/checkpoints",
        "log_path": "/tmp/train_poc_fix.log",
        "training_data_path": state["training_data_path"],
    })
    print(f"[done] ✅ elapsed {time.time()-t0:.1f}s", flush=True)
except SystemExit as e:
    print(f"[abort] SystemExit code={e.code} - trainer refused to train ({e})", flush=True)
except Exception as e:
    print(f"[error] type={type(e).__name__}: {e}", flush=True)
    import traceback
    traceback.print_exc()