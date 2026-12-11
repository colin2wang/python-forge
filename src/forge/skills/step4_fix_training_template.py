"""step4_fix_training_template.py

Diagnosis + fix: Qwen Base model repeating prompt root cause = training / inference template mismatch.

Fix: use apply_chat_template + Qwen ChatML format during training:
  <|im_start|>system\n{system}<|im_end|>\n
  <|im_start|>user\n{user}<|im_end|>\n
  <|im_start|>assistant\n{response}<|im_end|>\n

Write-back: ~/.forge/skills/step4_fix_training_template.py
Usage: train new version 50 steps to verify (prompt repetition issue fix)
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, "/home/bwang/.forge")
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

# === Load and parse v2 prompt, split system/user ===
V2_PROMPT_PATH = "/home/bwang/.forge/config/prompts/pages-audit-v2-cot.txt"


def parse_v2_prompt() -> tuple[str, str, str]:
    """Split v2 prompt into (system, user_template, few_shot_block).

    v2 prompt structure:
      [system]
      <system_text>
      [user]
      <user_template_with_{{pageText}}>
      ## Few-shot examples
      <few_shot>
      ## Task
      <task_section_with_{{fileName}}/{{pageNumber}}/...>
      Text to audit:
      {{pageText}}
    """
    with open(V2_PROMPT_PATH, "r", encoding="utf-8") as f:
        content = f.read()

    # system part: [system]... to [user]
    m_sys = re.search(r"\[system\](.*?)\[user\]", content, re.DOTALL)
    system = m_sys.group(1).strip() if m_sys else ""

    # user part: [user]... to end of file
    m_user = re.search(r"\[user\](.*)", content, re.DOTALL)
    user_full = m_user.group(1).strip() if m_user else ""

    # Extract few_shot part from user_full (starts with "## Few-shot examples")
    m_few = re.search(r"(## Few-shot .*)$", user_full, re.DOTALL)
    few_shot = m_few.group(1).strip() if m_few else ""
    user_template = user_full.replace(few_shot, "").strip() if few_shot else user_full

    return system, user_template, few_shot


def render_chatml(system: str, user_full: str, response: str = "") -> str:
    """Render Qwen ChatML format."""
    s = f"<|im_start|>system\n{system}<|im_end|>\n"
    s += f"<|im_start|>user\n{user_full}<|im_end|>\n"
    if response:
        s += f"<|im_start|>assistant\n{response}<|im_end|>\n"
    else:
        s += "<|im_start|>assistant\n"
    return s


# === Verify with transformer AutoTokenizer.apply_chat_template ===
from transformers import AutoTokenizer

BASE_MODEL_DIR = "/home/bwang/.cache/huggingface/hub/models/qwen--Qwen2.5-1.5B/snapshots/master"
tok = AutoTokenizer.from_pretrained(BASE_MODEL_DIR)
print(f"[tokenizer] {BASE_MODEL_DIR}")
print(f"[tokenizer] chat_template available: {tok.chat_template is not None}")

system, user_template, few_shot = parse_v2_prompt()
print(f"\n[parse] system: {len(system)} chars")
print(f"[parse] user_template: {len(user_template)} chars")
print(f"[parse] few_shot: {len(few_shot)} chars")

# Render Jin Ping Mei page 130
PAGE_TEXT = (
    "金瓶梅【崇祯本】 · 130 ·\n"
    "西门庆不由分说, 把月娘两只白生生腿扛在肩膀上, 那话插入牝中, 一任其莺恣蝶采, 殢雨尤云, 未肯即休。"
)
user_full = (user_template
             .replace("{{fileName}}", "金瓶梅（崇祯本）")
             .replace("{{pageNumber}}", "130")
             .replace("{{totalPages}}", "667")
             .replace("{{author}}", "兰陵笑笑生")
             .replace("{{subject}}", "古典小说")
             .replace("{{pageText}}", PAGE_TEXT))

# Wrap with ChatML
chatml = render_chatml(system, user_full + "\n" + few_shot)
print(f"\n[chatml] {len(chatml)} chars")
print(f"[chatml] last 200 chars: ...{chatml[-200:]}")

# === Change build_combined_cleaned output format ===
TRAIN_JSONL = "/home/bwang/.forge/data/training/cleaned/zhongxuanbu_pubaudit_v1.jsonl"
NEW_JSONL = "/home/bwang/.forge/data/training/cleaned/zhongxuanbu_pubaudit_v1_chatml.jsonl"

print(f"\n[step] convert {TRAIN_JSONL} -> {NEW_JSONL} (apply ChatML template)")

count_ok = 0
count_fail = 0
with open(TRAIN_JSONL, "r", encoding="utf-8") as fin, \
     open(NEW_JSONL, "w", encoding="utf-8") as fout:
    for line in fin:
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
            prompt = obj.get("prompt", "")
            response = obj.get("response", "")
            content = obj.get("content", "")

            if not prompt or not response:
                count_fail += 1
                continue

            # Extract pageText
            # prompt template may be old castxin (no {{pageText}}) or new chatml (has it)
            # Old castxin format: prompt = "Review the following...\n\n<pageText>\n...\n\n...JSON"
            # New messages format: prompt = "<pageText>" brief

            # Here don't reconstruct user template, directly use response as assistant, prompt as user
            chat_obj = [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt if "{{pageText}}" not in prompt else prompt},
                {"role": "assistant", "content": response}
            ]
            rendered = tok.apply_chat_template(chat_obj, tokenize=False)

            # Store back to castxin schema (prompt field = ChatML full string, response = assistant output)
            obj["prompt"] = rendered.split(f"<|im_start|>assistant\n")[-1].rsplit("<|im_end|>", 1)[0] if False else prompt
            obj["content"] = rendered
            obj["_chatml_full"] = rendered
            obj["_chatml_len"] = len(rendered)
            fout.write(json.dumps(obj, ensure_ascii=False) + "\n")
            count_ok += 1
        except Exception as e:
            count_fail += 1
            print(f"  [warn] {e}")

print(f"[result] ok={count_ok}, fail={count_fail}")
print(f"[result] wrote to {NEW_JSONL}")