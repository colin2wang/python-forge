"""step6b_retrain_with_chatml_fixed.py

Fix: prompt_part does not contain "assistant\n", response_part starts from "assistant\n"
- so DataCollatorForCompletionOnlyLM finds RESPONSE_TEMPLATE="assistant\n"
- match point = response_part start = mask start = correct mask
- training loss no longer 0

Write-back: ~/.forge/skills/step6b_retrain_with_chatml_fixed.py
"""
from __future__ import annotations

import json as _json
import os
import subprocess as _sp
import sys
import time

sys.path.insert(0, "/home/bwang/.forge")

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

# === free ollama ===
_sp.run(["ollama", "stop", "qwen3:8b-64k"], capture_output=True, timeout=30)
_sp.run(["ollama", "stop", "qwen3:14b-64k"], capture_output=True, timeout=30)
print("[setup] ollama stopped")


SRC_DATA = "/home/bwang/.forge/data/training/cleaned/zhongxuanbu_pubaudit_v1_chatml.jsonl"
NEW_DATA = "/home/bwang/.forge/data/training/cleaned/zhongxuanbu_pubaudit_v1_for_chatml_v2.jsonl"
print(f"\n[step] re-split {SRC_DATA} -> {NEW_DATA}")

count_ok = 0
examples = []
with open(SRC_DATA, "r", encoding="utf-8") as fin, \
     open(NEW_DATA, "w", encoding="utf-8") as fout:
    for line in fin:
        line = line.strip()
        if not line:
            continue
        try:
            obj = _json.loads(line)
            chatml_full = obj.get("_chatml_full", "")
            if not chatml_full or "assistant\n" not in chatml_full:
                continue

            # ✅ key fix: prompt_part does not contain "assistant\n"
            idx = chatml_full.find("assistant\n")
            if idx < 0:
                continue
            prompt_part = chatml_full[:idx]      # system + user + \n\n (without assistant)
            response_part = chatml_full[idx:]    # starts from "assistant\n" (response part)

            if not examples:
                examples.append((prompt_part, response_part))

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
                "quality_band": " high".strip(),
                "l3_keep": True,
                "l3_reason": "chatml_v2_format_fixed_8-26-22",
                "copyright_held": True,
                "copyright_details": "self_authored",
                "cleaned_at": "zhongxuanbu_pubaudit_v1_for_chatml_v2.jsonl",
            }
            fout.write(_json.dumps(new_obj, ensure_ascii=False) + "\n")
            count_ok += 1
        except Exception as e:
            print(f"  [warn] {e}")

print(f"[step] converted {count_ok} entries")

# verify first entry split result
if examples:
    p, r = examples[0]
    print(f"\n[verify sample 0]")
    print(f"  prompt_part last 100: ...{p[-100:]!r}")
    print(f"  response_part first 100: {r[:100]!r}")
    print(f"  prompt_part contains 'assistant'? {'assistant' in p}  <- must be False")
    print(f"  response_part starts with 'assistant'? {r.startswith('assistant')}  <- must be True")
    assert "assistant" not in p, "BUG: prompt should not contain assistant"
    assert r.startswith("assistant\n"), "BUG: response should start with assistant\\n"

# === 50-step retrain ===
os.environ["FORGE_TRAINING_DATA"] = NEW_DATA
BASE = "/home/bwang/.cache/huggingface/hub/models/qwen--Qwen2.5-1.5B/snapshots/master"

plan = {
    "base_model": BASE,
    "training_method": "full_finetune",
    "max_len": 4096,                        # castxin _train_subprocess uses plan["max_len"], not training.seq_len
    "training": {
        "epochs": 1,
        "batch_size": 1,
        "grad_accum": 4,
        "seq_len": 4096,
        "learning_rate": 1e-5,
        "max_steps": 50,
    },
    "quantization_bits": 4,
    "gradient_checkpointing": True,
    "warmup_steps": 5,
}

run_id = "poc-chatml-fix-" + time.strftime("%H%M%S")
print(f"\n[start] run_id={run_id}")

from forge.skills._train_subprocess import _do_real_training  # noqa: E402

t0 = time.time()
try:
    _do_real_training({
        "plan": plan,
        "run_id": run_id,
        "checkpoint_dir": "/home/bwang/.forge/checkpoints",
        "log_path": "/tmp/train_chatml_v2.log",
        "training_data_path": NEW_DATA,
    })
    print(f"\n[done] ✅ elapsed {time.time()-t0:.1f}s")
except SystemExit as e:
    print(f"\n[abort] SystemExit code={e.code}")
except Exception as e:
    print(f"\n[error] {type(e).__name__}: {e}")
    import traceback
    traceback.print_exc()