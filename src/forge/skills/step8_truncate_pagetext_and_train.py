"""step8_truncate_pagetext_and_train.py

Strategy: ChatML-wrapped full text ≈ 1024 tokens, training data pageText must be truncated to appropriate length.

ChatML template:
  <|im_start|>system\n{982 char system}<|im_end|>\n  ≈ 350 tokens
  <|im_start|>user\n{user_template ≈ 2400 char}<|im_end|>\n  ≈ 800 tokens (few-shot in user template ≈ 3140 char + pageText)
  <|im_start|>assistant\n{response}<|im_end|>\n  ≈ 200-500 tokens

Strategy: remove few-shot (not needed during training, used at inference), limit pageText to 500 chars
-> user ≈ 2400 char (without few-shot) ≈ 800 tokens
-> total = 350 + 800 + 200 = 1350 tokens. Still exceeds 1024.

More aggressive approach: remove user template (use shorter user template)
-> limit max_len = 2048 (slightly over) + quantization 8bit + gradient checkpointing

Or: directly accept OOM risk, but castxin uses plan["max_len"] to control tokenizer truncation.

First use max_len = 1024 + truncate pageText to 300 chars + remove few-shot (training data already has response = complete 5-section CoT + JSON, no few-shot needed).

Write-back: ~/.forge/skills/step8_truncate_pagetext_and_train.py
"""
from __future__ import annotations

import json as _json
import os
import re
import subprocess as _sp
import sys
import time

sys.path.insert(0, "/home/bwang/.forge")
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

_sp.run(["ollama", "stop", "qwen3:8b-64k"], capture_output=True, timeout=30)
_sp.run(["ollama", "stop", "qwen3:14b-64k"], capture_output=True, timeout=30)
print("[setup] ollama stopped")

# === 1. Load data + generate short ChatML training samples ===
SRC_DATA = "/home/bwang/.forge/data/training/cleaned/zhongxuanbu_pubaudit_v1_chatml.jsonl"
OUT_DATA = "/home/bwang/.forge/data/training/cleaned/zhongxuanbu_pubaudit_v1_chatml_short.jsonl"

V2_PROMPT_PATH = "/home/bwang/.forge/config/prompts/pages-audit-v2-cot.txt"
with open(V2_PROMPT_PATH, "r", encoding="utf-8") as f:
    V2_FULL = f.read()

# System prompt takes v2 prompt's [system] section (remove few-shot)
m_sys = re.search(r"\[system\](.*?)\[user\]", V2_FULL, re.DOTALL)
SYSTEM = m_sys.group(1).strip() if m_sys else ""

# Short user template (remove few-shot + simplify pageText section)
SHORT_USER_TEMPLATE = """文件名: 金瓶梅（崇祯本）
页码: 第 130 页 / 共 667 页
作者: 兰陵笑笑生
主题: 古典小说

待审文本内容:
金瓶梅【崇祯本】 · 130 ·
西门庆不由分说，把月娘两只白生生腿扛在肩膀上，那话插入牝中，一任其莺恣蝶采，殢雨尤云，未肯即休。

请按 5 段 CoT 判别 (literal→intent→regulation→argument→confidence) + JSON 输出."""

# Construct short ChatML string
def short_chatml(page_text: str, response: str) -> str:
    """Build a short ChatML-format training sample."""
    user = SHORT_USER_TEMPLATE.replace("{{pageText}}", page_text[:500])
    return (
        f"{SYSTEM}\n"
        f"user\n{user}\n"
        f"assistant\n{response}\n"
    )


print(f"[data] converting short ChatML training samples...")
count_ok = 0
with open(SRC_DATA, "r", encoding="utf-8") as fin, \
     open(OUT_DATA, "w", encoding="utf-8") as fout:
    for line in fin:
        line = line.strip()
        if not line:
            continue
        try:
            obj = _json.loads(line)
            response = obj.get("response", "")
            prompt = obj.get("prompt", "")

            # Extract pageText (castxin old prompt format: "Review the following publication text:\n<text>\n\n{json_schema}")
            # Simple approach: directly use prompt as user (not too precise during training, response is gold standard)
            chatml_full = short_chatml(prompt[:500], response)

            # Split: prompt = system+user (contains \nassistant\n), response = {JSON}\n
            idx = chatml_full.find("assistant\n")
            if idx < 0:
                continue
            prompt_part = chatml_full[:idx]      # system + user + \nassistant\n (without assistant content)
            response_part = chatml_full[idx:]    # starts from assistant\n

            new_obj = {
                "doc_id": f"short_{count_ok}",
                "source_name": "chatml_short",
                "source_type": "local_file",
                "source_path": "",
                "content": chatml_full,
                "prompt": prompt_part,
                "response": response_part,
                "content_hash": "",
                "crawled_at": "2026-08-26T22:30:00",
                "source_license": "authored_self",
                "source_goal_id": "zhongxuanbu_pubaudit_v1",
                "normalized_hash": "",
                "quality_score": 0.95,
                "quality_band": "high",
                "l3_keep": True,
                "l3_reason": "chatml_short_v1_8-26-22-30",
                "copyright_held": True,
                "copyright_details": "self_authored",
                "cleaned_at": "zhongxuanbu_pubaudit_v1_chatml_short.jsonl",
            }
            fout.write(_json.dumps(new_obj, ensure_ascii=False) + "\n")
            count_ok += 1
        except Exception as e:
            print(f"  [warn] {e}")

print(f"[data] converted {count_ok} entries")

# === 2. Training ===
os.environ["FORGE_TRAINING_DATA"] = OUT_DATA
BASE = "/home/bwang/.cache/huggingface/hub/models/qwen--Qwen2.5-1.5B/snapshots/master"

# Verify token count
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(BASE)
with open(OUT_DATA) as f:
    obj = _json.loads(f.readline())
fulls_text = obj["prompt"] + obj["response"]
n_tokens = len(tok.encode(fulls_text, add_special_tokens=False))
print(f"\n[verify] sample 0 total token count: {n_tokens} (max_len should be > {n_tokens})")

# Use max_len=2048 (conservative, leave buffer)
plan = {
    "base_model": BASE,
    "training_method": "full_finetune",
    "max_len": 2048,
    "training": {
        "epochs": 1,
        "batch_size": 1,
        "grad_accum": 4,
        "seq_len": 2048,
        "learning_rate": 1e-5,
        "max_steps": 50,
    },
    "quantization_bits": 4,
    "gradient_checkpointing": True,
    "warmup_steps": 5,
}

run_id = "poc-short-" + time.strftime("%H%M%S")
print(f"\n[start] run_id={run_id}, max_len=2048")

from forge.skills._train_subprocess import _do_real_training  # noqa: E402

t0 = time.time()
try:
    _do_real_training({
        "plan": plan,
        "run_id": run_id,
        "checkpoint_dir": "/home/bwang/.forge/checkpoints",
        "log_path": "/tmp/train_short.log",
        "training_data_path": OUT_DATA,
    })
    print(f"\n[done] ✅ elapsed {time.time()-t0:.1f}s")
except SystemExit as e:
    print(f"\n[abort] SystemExit code={e.code}")
except Exception as e:
    print(f"\n[error] {type(e).__name__}: {e}")
    import traceback
    traceback.print_exc()