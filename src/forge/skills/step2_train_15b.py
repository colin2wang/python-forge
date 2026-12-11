"""step2_train_15b.py — directly run 50-step PoC with Qwen2.5-1.5B

Qwen2.5-1.5B downloaded via modelscope to:
  /home/bwang/.cache/huggingface/hub/models/qwen--Qwen2.5-1.5B/snapshots/master/

modelscope uses lowercase qwen, which does not match transformers' default models--<owner>--<name> expectation.
Pass absolute path directly to from_pretrained, completely skipping symlink repair.

Runs via corex, all logs written to /tmp/.
"""
import os
import subprocess
import sys
import time

sys.path.insert(0, "/home/bwang/.forge")

# === env ===
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ["FORGE_TRAINING_DATA"] = "/home/bwang/.forge/data/training/cleaned/zhongxuanbu_pubaudit_v1.jsonl"

# === free ollama ===
subprocess.run(["ollama", "stop", "qwen3:8b-64k"], capture_output=True, timeout=30)
subprocess.run(["ollama", "stop", "qwen3:14b-64k"], capture_output=True, timeout=30)
print("[setup] ollama stopped", flush=True)

# === verify path ===
import json as _json
BASE_PATH = "/home/bwang/.cache/huggingface/hub/models/qwen--Qwen2.5-1.5B/snapshots/master"
cfg_file = f"{BASE_PATH}/config.json"
if not os.path.isfile(cfg_file):
    print(f"[FAIL] {cfg_file} does not exist")
    sys.exit(1)
cfg = _json.loads(open(cfg_file).read())
print(f"[setup] config.json visible, model_type={cfg.get('model_type')}, arch={cfg.get('architectures')}", flush=True)

# === load + train ===
from forge.skills._train_subprocess import _do_real_training  # noqa: E402

plan = {
    "base_model": BASE_PATH,  # absolute path, fully local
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

run_id = "poc-qwen25-1p5b-" + time.strftime("%H%M%S")
state = {"training_data_path": os.environ["FORGE_TRAINING_DATA"]}

print(f"[start] run_id={run_id}, base={BASE_PATH}", flush=True)
t0 = time.time()

try:
    _do_real_training({
        "plan": plan,
        "run_id": run_id,
        "checkpoint_dir": "/home/bwang/.forge/checkpoints",
        "log_path": "/tmp/train_step2.log",
        "training_data_path": state["training_data_path"],
    })
    print(f"\n[done] ✅ elapsed {time.time()-t0:.1f}s", flush=True)
except SystemExit as e:
    print(f"\n[abort] SystemExit code={e.code}", flush=True)
except Exception as e:
    print(f"\n[error] {type(e).__name__}: {e}", flush=True)
    import traceback
    traceback.print_exc()