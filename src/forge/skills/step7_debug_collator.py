"""step7_debug_collator.py — diagnose why collator does not mask

Write-back: ~/.forge/skills/step7_debug_collator.py
"""
from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, "/home/bwang/.forge")
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

from transformers import AutoTokenizer
from trl import DataCollatorForCompletionOnlyLM

tok = AutoTokenizer.from_pretrained(
    "/home/bwang/.cache/huggingface/hub/models/qwen--Qwen2.5-1.5B/snapshots/master"
)
tok.pad_token = tok.eos_token

# test v2 data first entry
NEW_DATA = "/home/bwang/.forge/data/training/cleaned/zhongxuanbu_pubaudit_v1_for_chatml_v2.jsonl"
with open(NEW_DATA) as f:
    obj = json.loads(f.readline())

prompt_part = obj["prompt"]
response_part = obj["response"]

print(f"=== data shape ===")
print(f"prompt_part length: {len(prompt_part)} chars")
print(f"prompt_part last 100: ...{prompt_part[-100:]!r}")
print(f"prompt_part contains assistant? {'assistant' in prompt_part}")
print(f"response_part first 100: {response_part[:100]!r}")
print(f"response_part starts with assistant? {response_part.startswith('assistant')}")

print(f"\n=== RESPONSE_TEMPLATE tokenize ===")
response_template = "assistant\n"
template_ids = tok.encode(response_template, add_special_tokens=False)
print(f"RESPONSE_TEMPLATE='{response_template}' -> {template_ids}")
print(f"token decode: {[tok.decode([i]) for i in template_ids]}")

# === full tokenize (same as castxin tok_fn) ===
fulls = prompt_part + response_part + ""
ids = tok(fulls, truncation=True, max_length=4096, padding=False)
input_ids = ids["input_ids"]
print(f"\n=== full tokenize ===")
print(f"total tokens: {len(input_ids)}")
print(f"first 30 token decode: {[tok.decode([i]) for i in input_ids[:30]]}")

# find assistant\n template ids position in input_ids
print(f"\n=== find template start ===")
match_pos = -1
for i in range(len(input_ids) - len(template_ids) + 1):
    if input_ids[i:i + len(template_ids)] == template_ids:
        match_pos = i
        print(f"  found template at pos {i}, token: {tok.decode([input_ids[i]])!r}")
        break

if match_pos < 0:
    print(f"  ❌ template '{response_template}' token_ids={template_ids} not found")
    print(f"  check tokenization assumption")
    print(f"  literal 'assistant\\n' position in prompt_part + response_part: {fulls.find('assistant\\n')}")
    # print decode of first 50 tokens in input_ids
    for i in range(min(100, len(input_ids))):
        if "assi" in tok.decode([input_ids[i]]).lower():
            print(f"  candidate @ {i}: {tok.decode([input_ids[i:i+5]])!r}")

# === run DataCollatorForCompletionOnlyLM to see what mask is ===
print(f"\n=== DataCollatorForCompletionOnlyLM ===")
collator = DataCollatorForCompletionOnlyLM(
    response_template=response_template,
    tokenizer=tok,
)
batch = collator([ids])
print(f"batch keys: {list(batch.keys())}")
print(f"input_ids shape: {batch['input_ids'].shape}")
labels = batch["labels"][0]
n_masked = (labels == -100).sum().item()
n_unmasked = (labels != -100).sum().item()
print(f"labels masked (-100): {n_masked}")
print(f"labels unmasked (loss): {n_unmasked}")

# print first 30 label + token to see mask start
print(f"\n=== first 30 labels (masked part) ===")
for i in range(min(40, len(labels))):
    t = input_ids[i] if i < len(input_ids) else tok.pad_token_id
    tok_str = tok.decode([t]) if t != tok.pad_token_id else "<pad>"
    lbl = labels[i].item()
    marker = "[MASK]" if lbl == -100 else f"[LBL={lbl}]"
    print(f"  {i:3d} {marker:12s} token_id={t:6d} {tok_str!r}")