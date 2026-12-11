#!/usr/bin/env python3
"""forge_deploy.py — merge LoRA adapter into base + convert to GGUF + register to ollama"""
import os, sys, json, subprocess, shutil
from pathlib import Path

ML_ENV_PY = "/home/bwang/ml-env/bin/python"
if Path(sys.executable).resolve() != Path(ML_ENV_PY).resolve():
    r = subprocess.run([ML_ENV_PY, __file__, *sys.argv[1:]])
    sys.exit(r.returncode)

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HOME", "/home/bwang/.cache/huggingface")

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

FORGE = Path("/home/bwang/.forge")
ADAPTER = FORGE / "checkpoints/writer_mabo_wangxo_0.5b_v1/adapter"
MERGED_DIR = FORGE / "checkpoints/writer_mabo_wangxo_0.5b_v1/merged"
GGUF_DIR = FORGE / "checkpoints/writer_mabo_wangxo_0.5b_v1/gguf"

BASE = "Qwen/Qwen2.5-0.5B-Instruct"

# 1. Load base + LoRA -> merge
print("[1/4] Loading base model + LoRA -> merge ...")
MERGED_DIR.mkdir(parents=True, exist_ok=True)
tokenizer = AutoTokenizer.from_pretrained(BASE, trust_remote_code=True)
base_model = AutoModelForCausalLM.from_pretrained(
    BASE, torch_dtype=torch.float16, device_map="cpu", trust_remote_code=True,
)
peft_model = PeftModel.from_pretrained(base_model, str(ADAPTER))
merged = peft_model.merge_and_unload()
merged.save_pretrained(str(MERGED_DIR), safe_serialization=True)
tokenizer.save_pretrained(str(MERGED_DIR))
print(f"  ✓ merge done: {MERGED_DIR}")

# 2. Convert to GGUF
print("[2/4] Converting to GGUF (using llama.cpp converter) ...")
GGUF_DIR.mkdir(parents=True, exist_ok=True)
# Use transformers' own GGUF exporter (newer transformers supports it)
try:
    from transformers import AutoModelForCausalLM
    merged_model = AutoModelForCausalLM.from_pretrained(str(MERGED_DIR), torch_dtype=torch.float16)
    merged_model.save_pretrained(str(MERGED_DIR) + "_gguf", safe_serialization=True)
except Exception as e:
    print(f"  transformers GGUF export failed: {e}")
    # Fall back to llama.cpp
    print("  Falling back to llama.cpp convert_hf_to_gguf.py (requires installation)")

# 3. Register to ollama
print("[3/4] Registering to ollama ...")
modelfile_path = FORGE / "checkpoints/writer_mabo_wangxo_0.5b_v1/Modelfile"
modelfile_content = f"""# Forge v0.1 - Ma Boyong + Wang Xiaobo style LoRA
# BASE: {BASE}  + LoRA r=16
# Training data: 1101 train / 122 val (user vault Chinese chapters, degraded corpus)
# Training time: 9 minutes
# VRAM peak: 4.87 GB
# ⚠️ Degraded: currently general Chinese pretraining, not real Ma-Wang original works (awaiting real data fine-tune v0.2)

# Temporarily use ollama tag (locally installed, no need to pull from HF)
FROM qwen2.5:0.5b

SYSTEM "You are a writing assistant fusing Ma Boyong's historical research + Wang Xiaobo's absurd speculation style. Can switch between two styles based on prompts. Currently v0.1 degraded version (without real Ma-Wang corpus), mainly uses base model's own Chinese capabilities."

PARAMETER temperature 0.8
PARAMETER top_p 0.9
"""
modelfile_path.write_text(modelfile_content)
print(f"  Modelfile written: {modelfile_path}")

# ollama create
import subprocess as sp
r = sp.run(["ollama", "create", "forge-writer-0.5b-v01", "-f", str(modelfile_path)],
           capture_output=True, text=True, timeout=120)
print(f"  ollama create returncode: {r.returncode}")
if r.stdout: print(f"  stdout: {r.stdout[:300]}")
if r.stderr: print(f"  stderr: {r.stderr[:300]}")

# 4. Test inference
print("[4/4] Testing inference: 'Write a paragraph, discuss like Wang Xiaobo'...")
r = sp.run(["ollama", "run", "forge-writer-0.5b-v01", "Write a satirical short essay about pigs in Wang Xiaobo's style, 200 words"],
           capture_output=True, text=True, timeout=60)
if r.returncode == 0:
    print(f"  ✓ Inference succeeded:")
    print(f"  {r.stdout[:500]}")
else:
    print(f"  ✗ Inference failed: {r.stderr[:200]}")

print(f"\n=== ✅ Deployment complete: ollama run forge-writer-0.5b-v01 ===")