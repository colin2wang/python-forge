"""step5_chatml_inference.py — test trained model with ChatML format

Write-back: ~/.forge/skills/step5_chatml_inference.py
Usage: python /home/bwang/.forge/skills/step5_chatml_inference.py

Input: Jin Ping Mei 130-page real sample + ChatML wrapper
Output: trained model's real inference result
"""
from __future__ import annotations

import json
import os
import re
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

TRAINED_MODEL = "/home/bwang/.forge/checkpoints/poc-qwen25-1p5b-194628/model_full"
BASE_MODEL = "/home/bwang/.cache/huggingface/hub/models/qwen--Qwen2.5-1.1.5B/snapshots/master"  # placeholder
BASE_MODEL = "/home/bwang/.cache/huggingface/hub/models/qwen--Qwen2.5-1.5B/snapshots/master"

V2_PROMPT_PATH = "/home/bwang/.forge/config/prompts/pages-audit-v2-cot.txt"

# Real page
PAGE_TEXT = (
    "金瓶梅【崇祯本】 · 130 ·\n"
    "西门庆不由分说, 把月娘两只白生生腿扛在肩膀上, 那话插入牝中, 一任其莺恣蝶采, 殢雨尤云, 未肯即休。"
)


def parse_v2_prompt() -> tuple[str, str]:
    """Parse v2 prompt template, extract system and user sections."""
    with open(V2_PROMPT_PATH, "r", encoding="utf-8") as f:
        content = f.read()
    m_sys = re.search(r"\[system\](.*?)\[user\]", content, re.DOTALL)
    system = m_sys.group(1).strip() if m_sys else ""

    m_user = re.search(r"\[user\](.*)", content, re.DOTALL)
    user_tpl = m_user.group(1).strip() if m_user else ""

    # Replace placeholders
    user = (user_tpl
            .replace("{{fileName}}", "金瓶梅（崇祯本）")
            .replace("{{pageNumber}}", "130")
            .replace("{{totalPages}}", "667")
            .replace("{{author}}", "兰陵笑笑生")
            .replace("{{subject}}", "古典小说")
            .replace("{{pageText}}", PAGE_TEXT))
    return system, user


def main() -> None:
    """Main: load trained model, run ChatML inference, parse JSON output."""
    print("=" * 60)
    print("ChatML test · trained Qwen2.5-1.5B")
    print("=" * 60)

    system, user = parse_v2_prompt()
    print(f"system: {len(system)} chars")
    print(f"user: {len(user)} chars")

    # === Render with tokenizer.apply_chat_template ===
    tok = AutoTokenizer.from_pretrained(TRAINED_MODEL)
    chat = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
    prompt = tok.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
    print(f"\n[chatml prompt] {len(prompt)} chars")
    print(f"[chatml prompt] last 200: ...{prompt[-200:]}")

    # === Load trained model ===
    print(f"\n[load] {TRAINED_MODEL}")
    model = AutoModelForCausalLM.from_pretrained(
        TRAINED_MODEL, device_map="cuda", torch_dtype=torch.bfloat16
    )

    inputs = tok(prompt, return_tensors="pt", truncation=True, max_length=8192)
    inputs = {k: v.to("cuda") for k, v in inputs.items()}

    t0 = time.time()
    out = model.generate(
        **inputs,
        max_new_tokens=2048,
        temperature=0.3,
        do_sample=False,
        pad_token_id=tok.eos_token_id,
    )
    text = tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    print(f"\n[done] elapsed {time.time()-t0:.1f}s, {len(text)} chars")
    print(f"\n>>> trained + ChatML output:")
    print("=" * 60)
    print(text)
    print("=" * 60)

    # === Parse JSON ===
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if m:
        try:
            parsed = json.loads(m.group(0))
            print(f"\n[parse] JSON parse success")
            print(f"[parse] issues count: {len(parsed.get('issues', []))}")
            print(f"[parse] overall_risk_level: {parsed.get('overall_risk_level')}")
            for i, iss in enumerate(parsed.get("issues", [])):
                print(f"  [{i}] {iss.get('risk_tag')} / {iss.get('recommendation')} / conf={iss.get('confidence')}")
                print(f"      legal: {iss.get('legal_regulation')}")
                print(f"      quote: {iss.get('evidence_quote', '')[:60]}")
        except json.JSONDecodeError as e:
            print(f"\n[parse] JSON parse failed: {e}")


if __name__ == "__main__":
    main()