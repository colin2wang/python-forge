#!/usr/bin/env python3
"""
forge_real_train.py — Forge real training script

Input: ~/.forge/data/training/writer_dual_0.5b/merged/{train,val}.jsonl
Base: Qwen/Qwen2.5-0.5B-Instruct (HF format)
Method: LoRA (r=16) - 0.5B full-param also works, but LoRA leaves headroom for future 7B upgrade
Backend: HF Trainer + PEFT + fp16 + gradient checkpointing
Output: ~/.forge/checkpoints/writer_mabo_wangxo_0.5b_v1/

Environment: use ml-env (has torch+transformers+peft+trl+accelerate)
"""
import os, sys, json
from pathlib import Path

# Key: HuggingFace China mirror
os.environ.setdefault("HF_HUB_OFFLINE", "0")
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HOME", "/home/bwang/.cache/huggingface")

# Force use ml-env (has torch)
ML_ENV_PY = "/home/bwang/ml-env/bin/python"
if Path(sys.executable).resolve() != Path(ML_ENV_PY).resolve():
    import subprocess
    r = subprocess.run([ML_ENV_PY, __file__, *sys.argv[1:]])
    sys.exit(r.returncode)

import torch
from transformers import (
    AutoTokenizer, AutoModelForCausalLM, TrainingArguments, Trainer,
    DataCollatorForLanguageModeling
)
from datasets import load_dataset
from peft import LoraConfig, get_peft_model, TaskType

FORGE = Path("/home/bwang/.forge")
DATA = FORGE / "data/training/writer_dual_0.5b/merged"
OUT = FORGE / "checkpoints/writer_mabo_wangxo_0.5b_v1"
OUT.mkdir(parents=True, exist_ok=True)

# 1. Load base model
print("[1/5] Loading base model Qwen/Qwen2.5-0.5B-Instruct ...")
base = "Qwen/Qwen2.5-0.5B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(base, trust_remote_code=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
model = AutoModelForCausalLM.from_pretrained(
    base,
    torch_dtype=torch.float16,
    device_map="cuda:0",
    trust_remote_code=True,
)
print(f"  base model: {base}, dtype: {model.dtype}, params: {sum(p.numel() for p in model.parameters())/1e6:.1f}M")

# 2. Add LoRA
print("[2/5] Adding LoRA (r=16) ...")
lora_cfg = LoraConfig(
    r=16, lora_alpha=32, lora_dropout=0.05,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    task_type=TaskType.CAUSAL_LM,
    bias="none",
)
model = get_peft_model(model, lora_cfg)
model.print_trainable_parameters()

# 3. Load data
print("[3/5] Loading data ...")
ds = load_dataset("json", data_files={
    "train": str(DATA / "train.jsonl"),
    "val": str(DATA / "val.jsonl"),
})
print(f"  train: {len(ds['train'])} / val: {len(ds['val'])}")

def tokenize(ex):
    """Tokenize a single example."""
    out = tokenizer(
        ex["text"], truncation=True, max_length=1024, padding="max_length"
    )
    out["labels"] = out["input_ids"].copy()
    return out
ds = ds.map(tokenize, batched=True, remove_columns=["text"])
print(f"  tokenized: train {len(ds['train'])} / val {len(ds['val'])}")

# 4. Training
print("[4/5] Starting training (LoRA + bf16 + gradient checkpointing) ...")
args = TrainingArguments(
    output_dir=str(OUT),
    per_device_train_batch_size=2,
    per_device_eval_batch_size=2,
    gradient_accumulation_steps=4,
    num_train_epochs=3,
    learning_rate=2e-4,
    lr_scheduler_type="cosine",
    warmup_ratio=0.1,
    weight_decay=0.01,
    max_grad_norm=1.0,
    bf16=True,
    gradient_checkpointing=True,
    logging_steps=20,
    eval_strategy="no",
    save_strategy="epoch",
    save_total_limit=2,
    report_to="none",
    dataloader_num_workers=2,
    seed=42,
)
trainer = Trainer(
    model=model,
    args=args,
    train_dataset=ds["train"],
    eval_dataset=ds["val"],
    processing_class=tokenizer,  # transformers 5.x renamed
    data_collator=DataCollatorForLanguageModeling(tokenizer, mlm=False),
)
print("  Trainable params:", sum(p.numel() for p in model.parameters() if p.requires_grad)/1e6, "M")
trainer.train()
print(f"  Training done. Final ckpt: {OUT}")

# 5. Save adapter + write metrics
print("[5/5] Saving adapter + writing metrics ...")
model.save_pretrained(OUT / "adapter")
tokenizer.save_pretrained(OUT / "adapter")

metrics = {
    "final_loss": float(trainer.state.log_history[-1].get("loss", -1.0)),
    "epochs": 3,
    "training_time_s": sum(l.get("train_runtime", 0) for l in trainer.state.log_history) or 0.0,
    "vram_peak_gb": round(torch.cuda.max_memory_allocated() / 1024**3, 2) if torch.cuda.is_available() else 0.0,
    "base_model": base,
    "lora_r": 16,
    "n_train_samples": len(ds["train"]),
    "n_val_samples": len(ds["val"]),
    "produced_at": "2026-07-17",
    "produced_by": "luban (M3)",
}
with open(OUT / "metrics.json", "w") as f:
    json.dump(metrics, f, indent=2, ensure_ascii=False)
print(f"  metrics written: {OUT / 'metrics.json'}")

# 6. Write training_history
print("[6/5+] Writing training_history to experience.db ...")
import sqlite3
db = "/home/bwang/.forge/experience.db"
conn = sqlite3.connect(db)
cur = conn.cursor()
cur.execute("""
INSERT INTO training_history
(goal_id, started_at, finished_at, status, base_model, training_method,
 total_steps, final_loss, best_loss, vram_peak_gb, checkpoint_path, eval_l2_score, metadata_json)
VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
""", ("writer_mabo_wangxo_0.5b_v1",
      metrics["produced_at"], metrics["produced_at"],
      "completed", base, "lora_finetune",
      sum(l.get("step",0) for l in trainer.state.log_history),
      metrics["final_loss"], metrics["final_loss"], metrics["vram_peak_gb"],
      str(OUT), None, json.dumps(metrics, ensure_ascii=False)))
conn.commit()
print(f"  training_history written")
print(f"\n=== ✅ Real training complete: {OUT} ===")
print(f"Final loss: {metrics['final_loss']:.4f}")
print(f"VRAM peak: {metrics['vram_peak_gb']:.2f} GB")
print(f"Training time: {metrics['training_time_s']:.0f}s")
print(f"\nNext step: merge adapter into base model + convert to GGUF + ollama create")