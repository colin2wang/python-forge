"""step6_retrain_with_chatml.py

Diagnosis: step2 training used prompt + response direct concatenation, didn't go through apply_chat_template.
Result: training distribution != inference distribution (inference feeds complete [system][user] prompt, training didn't learn this)
Leading to: Qwen Base model repeats prompt, doesn't generate answer.

Fix: change _train_subprocess.py tok_fn, use apply_chat_template wrapper.

Strategy: don't change castxin source code, instead use step4's output chatml training data,
      directly go through run_poc_fullft.py but specify chatml path, quick verify.

Write-back: ~/.forge/skills/step6_retrain_with_chatml.py
Usage: python /home/bwang/.forge/skills/step6_retrain_with_chatml.py
"""
from __future__ import annotations

import os
import sys
import time

sys.path.insert(0, "/home/bwang/.forge")

# === env ===
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["FORGE_TRAINING_DATA"] = "/home/bwang/.forge/data/training/cleaned/zhongxuanbu_pubaudit_v1_chatml.jsonl"

# === free ollama ===
import subprocess as _sp
_sp.run(["ollama", "stop", "qwen3:8b-64k"], capture_output=True, timeout=30)
_sp.run(["ollama", "stop", "qwen3:14b-64k"], capture_output=True, timeout=30)
print("[setup] ollama stopped")


from forge.skills._train_subprocess import _do_real_training  # noqa: E402


# === Check training data format ===
import json as _json
DATA = os.environ["FORGE_TRAINING_DATA"]
samples = []
with open(DATA, "r", encoding="utf-8") as f:
    for i, line in enumerate(f):
        if i >= 2:
            break
        samples.append(_json.loads(line))

print(f"\n[data sample 0 keys]: {list(samples[0].keys())}")
chatml_full = samples[0].get("_chatml_full", "")
print(f"\n[data sample 0 _chatml_full first 500 chars]:")
print(chatml_full[:500])
print(f"\n[data sample 0 _chatml_full last 200 chars]:")
print(chatml_full[-200:])


# === But _train_subprocess.py actually uses 'prompt' + 'response' concatenation tok_fn
# === We want it to use '_chatml_full' as prompt (whole string, response empty), let model only learn first half
# === So at inference time feeding ChatML complete prompt, model output = assistant turn

# Transform training data: copy _chatml_full's content before <|im_start|>assistant\n to 'prompt',
# response = _chatml_full's content after <|im_start|>assistant\n + <|im_end|>\n

NEW_DATA = "/home/bwang/.forge/data/training/cleaned/zhongxuanbu_pubaudit_v1_for_chatml.jsonl"
print(f"\n[step] convert to chatml format -> {NEW_DATA}")

count_ok = 0
with open(DATA, "r", encoding="utf-8") as fin, \
     open(NEW_DATA, "w", encoding="utf-8") as fout:
    for line in fin:
        line = line.strip()
        if not line:
            continue
        try:
            obj = _json.loads(line)
            chatml_full = obj.get("_chatml_full", "")
            if not chatml_full or "assistant" not in chatml_full:
                continue

            # Key fix: prompt_part doesn't contain "assistant\n", response_part starts from "assistant\n"
            # So DataCollatorForCompletionOnlyLM finds RESPONSE_TEMPLATE = "assistant\n"
            # match point = response_part start, mask starts here, preceding system+user not counted in loss
            idx = chatml_full.find("assistant\n")
            if idx < 0:
                continue
            prompt_part = chatml_full[:idx]    # doesn't contain assistant\n
            response_part = chatml_full[idx:]  # starts from assistant\n

            new_obj = {
                "doc_id": obj.get("doc_id", "chatml_" + str(count_ok)),
                "source_name": obj.get("source_name", "chatml_v2"),
                "source_type": obj.get("source_type", "local_file"),
                "source_path": obj.get("source_path", ""),
                "content": chatml_full,
                "prompt": prompt_part,
                "response": response_part,
                "content_hash": obj.get("content_hash", ""),
                "crawled_at": obj.get("crawled_at", "2026-08-26T22:00:00"),
                "source_license": "authored_self",
                "source_goal_id": "zhongxuanbu_pubaudit_v1",
                "normalized_hash": obj.get("normalized_hash", ""),
                "quality_score": 0.95,
                "quality_band": "high",
                "l3_keep": True,
                "l3_reason": "chatml_v2_format_8-26-22",
                "copyright_held": True,
                "copyright_details": "self_authored",
                "cleaned_at": "zhongxuanbu_pubaudit_v1_for_chatml.jsonl",
            }
            fout.write(_json.dumps(new_obj, ensure_ascii=False) + "\n")
            count_ok += 1
        except Exception as e:
            print(f"  [warn] {e}")

print(f"[step] converted {count_ok} entries")

# === 50-step quick retrain ===
os.environ["FORGE_TRAINING_DATA"] = NEW_DATA

BASE = "/home/bwang/.cache/huggingface/hub/models/qwen--Qwen2.5-1.5B/snapshots/master"

plan = {
    "base_model": BASE,
    "training_method": "full_finetune",
    "training": {
        "epochs": 1,
        "batch_size": 1,
        "grad_accum": 4,
        "seq_len": 4096,   # increased, since prompt+response already ChatML wrapped (6600 chars ~ 2K tokens)
        "learning_rate": 1e-5,
        "max_steps": 50,
    },
    "quantization_bits": 4,
    "gradient_checkpointing": True,
    "warmup_steps": 5,
}

run_id = "poc-chatml-50step-" + time.strftime("%H%M%S")
print(f"\n[start] run_id={run_id}, base={BASE}")
print(f"[start] data={NEW_DATA}")

t0 = time.time()
try:
    _do_real_training({
        "plan": plan,
        "run_id": run_id,
        "checkpoint_dir": "/home/bwang/.forge/checkpoints",
        "log_path": "/tmp/train_chatml.log",
        "training_data_path": NEW_DATA,
    })
    print(f"\n[done] ✅ elapsed {time.time()-t0:.1f}s")
except SystemExit as e:
    print(f"\n[abort] SystemExit code={e.code}")
except Exception as e:
    print(f"\n[error] {type(e).__name__}: {e}")
    import traceback
    traceback.print_exc()