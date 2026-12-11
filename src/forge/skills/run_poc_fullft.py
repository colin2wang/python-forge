"""run_poc_fullft.py — Qwen2.5-1.5B-Base PoC (real training 30 steps, verify full chain)

Contingency: Qwen3-1.7B transformers/trl torchvision conflict; use Forge v1-verified Qwen2.5-1.5B to get through.
W1 upgrade: switch to Qwen3-1.7B-Base after PoC passes.

argparse lets cron / castxin invoke; default runs in background, writes to checkpoints/<run_id>/
"""
import argparse
import os
import sys
import time
import json

# Set env var default path, avoid session_state missing pass-through
os.environ["FORGE_TRAINING_DATA"] = "/home/bwang/.forge/data/training/cleaned/zhongxuanbu_pubaudit_v1.jsonl"
sys.path.insert(0, "/home/bwang/.forge")

from forge.skills._train_subprocess import _do_real_training  # type: ignore  # noqa


def main() -> None:
    """CLI entry: run PoC full finetune."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_model", default="Qwen/Qwen2.5-1.5B")
    parser.add_argument("--training_data_path",
                        default="/home/bwang/.forge/data/training/cleaned/zhongxuanbu_pubaudit_v1.jsonl")
    parser.add_argument("--checkpoint_dir", default="/home/bwang/.forge/checkpoints")
    parser.add_argument("--max_steps", type=int, default=30)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--seq_len", type=int, default=512)
    parser.add_argument("--learning_rate", type=float, default=1e-5)
    parser.add_argument("--run_id", default="manual-poc-qwen25")
    args = parser.parse_args()

    # Download 1.5B base if missing
    import subprocess as _sp
    cache = os.path.expanduser("~/.cache/huggingface/hub/models--Qwen--Qwen2.5-1.5B")
    if not os.path.isdir(cache):
        print(f"[setup] downloading {args.base_model} to HF cache...", flush=True)
        try:
            _sp.run(["python", "-c", f"from modelscope import snapshot_download; snapshot_download('qwen/Qwen2.5-1.5B', cache_dir='/home/bwang/.cache/huggingface/hub')"], timeout=600)
        except Exception as e:
            print(f"modelscope fail, try hf-mirror: {e}", flush=True)
            os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
            os.environ["HUGGINGFACE_HUB_ENDPOINT"] = "https://hf-mirror.com"
            from huggingface_hub import snapshot_download
            snapshot_download("Qwen/Qwen2.5-1.5B", cache_dir="/home/bwang/.cache/huggingface/hub")

    plan = {
        "base_model": args.base_model,
        "training_method": "full_finetune",
        "training": {
            "epochs": args.epochs,
            "batch_size": 1,
            "grad_accum": 4,
            "seq_len": args.seq_len,
            "learning_rate": args.learning_rate,
            "max_steps": args.max_steps,
        },
        "quantization_bits": 4,
        "gradient_checkpointing": True,
        "warmup_steps": 5,
    }
    state = {"training_data_path": args.training_data_path}

    log_path = "/tmp/train_poc.log"
    print(f"[start] base={args.base_model} data={args.training_data_path} max_steps={args.max_steps}", flush=True)

    t0 = time.time()
    _do_real_training({
        "plan": plan,
        "run_id": args.run_id,
        "checkpoint_dir": args.checkpoint_dir,
        "log_path": log_path,
        "training_data_path": args.training_data_path,
    })
    print(f"[done] elapsed {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()