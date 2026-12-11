"""skills/qlora_train.py — QLoRA trainer wrapper (Recipe optimized version)

Recipe improvements (Phase dimension #2):
  1. chat-template prompt: "Please continue in writer style:\n{content[:600]}\n\nContinue:"
  2. DataCollatorForCompletionOnlyLM (only compute response loss)
  3. gradient_checkpointing=True (VRAM friendly)
  4. neftune noise alpha (prevent overfit)

CLI: python3 -m skills.qlora_train --goal writer_dual_lit_v1
"""

from __future__ import annotations
import os, sys, json, time, hashlib
import numpy as np
if not hasattr(np, "long"): np.long = np.int_
if not hasattr(np, "ulong"): np.ulong = np.uint

import argparse
import torch
from transformers import (
    AutoModelForCausalLM, AutoTokenizer,
    BitsAndBytesConfig, TrainingArguments,
    DataCollatorForLanguageModeling,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from datasets import Dataset

# chat-template for completion-only LM
PROMPT_TEMPLATE = "Please continue in writer style:\n{content}\n\nContinue:"
RESPONSE_MARKER = "\n\nContinue:"

DEFAULT_PLAN = {
    "base_model": "Qwen/Qwen2.5-0.5B-Instruct",
    "lora_r": 32,
    "alpha": 64,
    "batch_size": 4,
    "grad_accum": 2,
    "max_len": 1024,
    "epochs": 2,
}


def build_dataset(jsonl_path: str, tokenizer, *, max_len: int = 1024,
                  response_template: str = RESPONSE_MARKER) -> Dataset:
    """Build prompt+response training data (response-only loss via collator)"""
    import json as _json
    texts = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line: continue
            try: d = _json.loads(line)
            except Exception: continue
            content = d.get("content") or d.get("text") or ""
            if not content or len(content) < 100: continue
            # slice (if too long, take first 600 + last 400)
            head = content[:600].strip()
            tail = content[600:1000].strip()
            if tail:
                full = f"{PROMPT_TEMPLATE.format(content=head)}\n{tail}"
            else:
                # too short, use directly as response, prompt is empty
                full = f"{PROMPT_TEMPLATE.format(content='(no context, please improvise freely)')}\n{content}"
            texts.append(full)

    ds = Dataset.from_dict({"text": texts})

    def tok_fn(ex):
        """Tokenize one batch of texts to fixed-length padded sequences."""
        return tokenizer(ex["text"], truncation=True, max_length=max_len, padding="max_length")
    ds = ds.map(tok_fn, batched=True, remove_columns=["text"])
    return ds


def train(*,
          jsonl_path: str,
          base_model: str = DEFAULT_PLAN["base_model"],
          lora_r: int = DEFAULT_PLAN["lora_r"],
          alpha: int = DEFAULT_PLAN["alpha"],
          batch_size: int = DEFAULT_PLAN["batch_size"],
          grad_accum: int = DEFAULT_PLAN["grad_accum"],
          max_len: int = DEFAULT_PLAN["max_len"],
          epochs: int = DEFAULT_PLAN["epochs"],
          lr: float = None,         # default adaptive lora=2e-4 / full_ft=2e-5
          neftune: float = 5.0,
          training_method: str = "lora",   # lora | full_finetune
          full_optim: str = "paged_adamw_8bit",   # full_finetune optimizer
          gradient_checkpointing: bool = True,    # full_finetune grad ckpt switch
          output_dir: str = None):
    """Main training entry (synchronously starts real training call)"""
    if output_dir is None:
        ts = time.strftime("%Y%m%d-%H%M%S")
        output_dir = os.path.expanduser(f"~/.forge/checkpoints/lit-{ts}")
    os.makedirs(output_dir, exist_ok=True)

    # lr adaptive: full_finetune default 2e-5, lora default 2e-4
    if lr is None:
        lr = 2e-5 if training_method == "full_finetune" else 2e-4

    # directly call _train_subprocess underlying, no more wrapper subprocess
    # (switching to subprocess multi-fire too complex; we directly enter _do_real_training)
    import sys
    sys.path.insert(0, os.path.expanduser("~/.forge"))
    from forge.skills._train_subprocess import _do_real_training

    plan = {
        "training_method": training_method,
        "base_model": base_model,
        "lora_r": lora_r, "alpha": alpha,
        "batch_size": batch_size, "grad_accum": grad_accum,
        "max_len": max_len, "epochs": epochs,
        "lr": lr, "neftune": neftune,
        "full_optim": full_optim,
        "gradient_checkpointing": gradient_checkpointing,
    }
    print(f"[qlora_train] method={training_method} lr={lr} optim={full_optim} grad_ckpt={gradient_checkpointing}", flush=True)
    payload = {
        "plan": plan,
        "run_id": "lit-" + hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()[:16],
        "checkpoint_dir": os.path.expanduser("~/.forge/checkpoints"),
        "log_path": os.path.expanduser("~/.forge/logs/train.log"),
        "training_data_path": jsonl_path,
    }

    print(f"[qlora_train] output_dir={output_dir}", flush=True)
    print(f"[qlora_train] plan={plan}", flush=True)
    print(f"[qlora_train] data={jsonl_path} ({os.path.getsize(jsonl_path)//1024}KB)", flush=True)

    # direct call — simpler than subprocess, exceptions visible directly
    _do_real_training(payload)

    # copy adapter to output_dir (keep _train_subprocess writing to checkpoint_dir/<run_id>/adapter/)
    src_adapter = os.path.join(payload["checkpoint_dir"], payload["run_id"], "adapter")
    if os.path.isdir(src_adapter):
        import shutil
        for f in os.listdir(src_adapter):
            shutil.copyfile(os.path.join(src_adapter, f), os.path.join(output_dir, f))
        print(f"[qlora_train] adapter copied to {output_dir}", flush=True)
    return output_dir


def main():
    """CLI entry."""
    p = argparse.ArgumentParser()
    p.add_argument("--goal", default="writer_dual_lit_v1")
    p.add_argument("--training-method", choices=["lora", "full_finetune"], default="lora")
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--lora-r", type=int, default=32)
    p.add_argument("--alpha", type=int, default=64)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--output-dir", default=None)
    args = p.parse_args()

    # Goal -> cleaned jsonl path
    goal_to_clean = {
        "writer_dual_lit_v1": "/home/bwang/.forge/data/training/cleaned/writer_dual_lit_v1.jsonl",
        "writer_dual_0.5b_collect_v1": "/home/bwang/.forge/data/training/cleaned/writer_dual_0.5b_collect_v1.jsonl",
        "writer_mabo_wangxo_v1": "/home/bwang/.forge/data/training/cleaned/writer_mabo_wangxo_v1.jsonl",
        "writer_mabo_wangxo_v1_aug": "/home/bwang/.forge/data/training/augmented/writer_mabo_wangxo_v1_aug.jsonl",
    }
    jsonl = goal_to_clean.get(args.goal)
    if not jsonl or not os.path.isfile(jsonl):
        print(f"cleaned jsonl not found for {args.goal}")
        sys.exit(1)

    out = train(
        jsonl_path=jsonl,
        epochs=args.epochs,
        lora_r=args.lora_r,
        alpha=args.alpha,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        lr=args.lr,
        training_method=args.training_method,
        output_dir=args.output_dir,
    )
    print(f"\n[qlora_train] DONE -> {out}")


if __name__ == "__main__":
    main()