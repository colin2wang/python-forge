"""step3_inference_poc.py — post-training inference PoC

Write-back: ~/.forge/skills/step3_inference_poc.py
Usage: python -m skills.step3_inference_poc

Input: Jin Ping Mei page 130 real sample
Output: trained 5-section CoT + JSON + benchmark against 14:47 baseline
"""
from __future__ import annotations

import json
import os
import sys
import time
import urllib.request

# === Load v2 prompt ===
V2_PROMPT_PATH = "/home/bwang/.forge/config/prompts/pages-audit-v2-cot.txt"
BASE_MODEL_DIR = "/home/bwang/.cache/huggingface/hub/models/qwen--Qwen2.5-1.5B/snapshots/master"
TRAINED_MODEL_DIR = "/home/bwang/.forge/checkpoints/poc-qwen25-1p5b-194628/model_full"


def load_v2_prompt() -> str:
    """Read v2 prompt template file."""
    with open(V2_PROMPT_PATH, "r", encoding="utf-8") as f:
        return f.read()


def fill_prompt(tpl: str, page_text: str) -> str:
    """Fill prompt template placeholders with page metadata."""
    return (tpl.replace("{{fileName}}", "金瓶梅（崇祯本）")
                .replace("{{pageNumber}}", "130")
                .replace("{{totalPages}}", "667")
                .replace("{{author}}", "兰陵笑笑生")
                .replace("{{subject}}", "古典小说")
                .replace("{{pageText}}", page_text))


JPM_130 = (
    "金瓶梅【崇祯本】 · 130 ·\n"
    "西门庆不由分说, 把月娘两只白生生腿扛在肩膀上, 那话插入牝中, 一任其莺恣蝶采, 殢雨尤云, 未肯即休。"
)


def infer_with_transformers(model_path: str, prompt: str) -> str:
    """Directly load trained model + generate via transformers."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"[load] {model_path}", flush=True)
    tok = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(
        model_path, device_map="cuda", torch_dtype=torch.bfloat16,
    )
    inputs = tok(prompt, return_tensors="pt", truncation=True, max_length=4096)
    inputs = {k: v.to("cuda") for k, v in inputs.items()}

    t0 = time.time()
    out = model.generate(
        **inputs,
        max_new_tokens=1500,
        temperature=0.3,
        do_sample=False,
        pad_token_id=tok.eos_token_id,
    )
    elapsed = time.time() - t0
    text = tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    print(f"[done] elapsed {elapsed:.1f}s, {len(text)} chars", flush=True)
    return text


def parse_output(text: str) -> dict | None:
    """Extract first JSON object from generated text."""
    import re
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


def eval_pubaudit_v2(pred: dict, page_text: str) -> dict:
    """Run pubaudit v2 evaluation metrics on prediction."""
    sys.path.insert(0, "/home/bwang/.forge")
    from forge.skills.metrics.pubaudit_eval import evaluate
    from forge.skills.metrics.pubaudit_eval_v2 import (
        chain_of_thought_quality, article_citation_accuracy
    )
    out = {}
    out.update(evaluate(pred, page_text, golden_tags=["A7"]))
    out["chain_of_thought_quality"] = chain_of_thought_quality(pred, use_llm_judge=True)
    out["article_citation_accuracy"] = article_citation_accuracy(
        pred, golden_corpus=[{"risk_tag": "A7", "legal_regulation": "PUBLISH_REG#25"}]
    )
    return out


def main() -> None:
    """Main: run trained vs base inference, evaluate, benchmark."""
    print("=" * 60)
    print("PoC inference test · trained Qwen2.5-1.5B + 5-section CoT + Jin Ping Mei page 130")
    print("=" * 60)

    tpl = load_v2_prompt()
    prompt = fill_prompt(tpl, JPM_130)

    # === 1. Trained ===
    if os.path.isdir(TRAINED_MODEL_DIR):
        print(f"\n[test 1] trained model ({TRAINED_MODEL_DIR})")
        text_trained = infer_with_transformers(TRAINED_MODEL_DIR, prompt)
        print(f"\n>>> trained output ({len(text_trained)} chars):")
        print(text_trained[:1500])
        parsed_trained = parse_output(text_trained)
    else:
        print(f"[skip] trained model directory not found: {TRAINED_MODEL_DIR}")
        parsed_trained = None

    # === 2. Pre-training (Base) comparison ===
    if os.path.isdir(BASE_MODEL_DIR):
        print(f"\n[test 2] pre-training base model ({BASE_MODEL_DIR})")
        text_base = infer_with_transformers(BASE_MODEL_DIR, prompt)
        print(f"\n>>> pre-training output ({len(text_base)} chars):")
        print(text_base[:1500])
        parsed_base = parse_output(text_base)
    else:
        print(f"[skip] base model directory not found: {BASE_MODEL_DIR}")
        parsed_base = None

    # === 3. Evaluate ===
    print("\n" + "=" * 60)
    print("Evaluation comparison")
    print("=" * 60)

    if parsed_trained:
        print(f"\n[trained] pubaudit_eval 6-dim evaluation:")
        scores = eval_pubaudit_v2(parsed_trained, JPM_130)
        for k, v in scores.items():
            print(f"  {k}: {v}")

    if parsed_base:
        print(f"\n[pre-training] pubaudit_eval 6-dim evaluation:")
        scores = eval_pubaudit_v2(parsed_base, JPM_130)
        for k, v in scores.items():
            print(f"  {k}: {v}")

    # === 4. Benchmark against 14:47 report ===
    print("\n" + "=" * 60)
    print("Benchmark against 14:47 report")
    print("=" * 60)
    print("14:47 report: 300 risk points / 29 BLOCK + 268 MODIFY + 1 MANUAL_REVIEW + 2 PASS (Jin Ping Mei 130-139)")
    print("17:15 report: 11 risk points / all MODIFY")
    print("v1.0 trained SLM expectation: >= 30 risk points/page + BLOCK >= 5%")


if __name__ == "__main__":
    main()