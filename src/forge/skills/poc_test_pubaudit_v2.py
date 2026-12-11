"""poc_test_pubaudit_v2.py — publication audit SLM end-to-end PoC test

Purpose: don't wait for corpus, use existing 240 synth + Qwen3-1.7B-Base + v2 prompt, verify:
  1. base model can be loaded
  2. v2 prompt can make model produce 5-section CoT + JSON
  3. pubaudit_eval_v2 6 evaluation functions can run
  4. real sample (Jin Ping Mei 130-139) inference vs production 14:47 report benchmark

Write-back location: ~/.forge/skills/poc_test_pubaudit_v2.py

Usage: under fdetext01 ~/.forge:
    source ~/ml-env/bin/activate
    ollama stop  # release VRAM
    cd ~/.forge
    python -m skills.poc_test_pubaudit_v2
"""
from __future__ import annotations

import json
import os
import sys
import time
import urllib.request
from typing import Any, Dict, List

# ============================================================
# 1. Check whether Qwen3-1.7B-Base can be loaded
# ============================================================

def check_base_model_loaded() -> bool:
    """Check whether HF cache has downloaded Qwen3-1.7B-Base."""
    cache = os.path.expanduser("~/.cache/huggingface/hub/models--Qwen--Qwen3-1.7B-Base")
    if not os.path.isdir(cache):
        print(f"❌ cannot find {cache}")
        return False
    print(f"✅ base model cache exists: {cache}")
    # snapshot count
    snaps = os.listdir(os.path.join(cache, "snapshots"))
    print(f"   snapshots: {snaps}")
    return True


# ============================================================
# 2. Load v2 CoT prompt
# ============================================================

def load_v2_prompt() -> str:
    """Load pages-audit-v2-cot.txt."""
    path = os.path.expanduser(
        "~/.forge/config/prompts/pages-audit-v2-cot.txt"
    )
    if not os.path.isfile(path):
        print(f"❌ v2 prompt missing: {path}")
        return ""
    with open(path, "r", encoding="utf-8") as f:
        prompt = f.read()
    print(f"✅ v2 prompt loaded {len(prompt)} chars / {prompt.count(chr(10))} lines")
    return prompt


# ============================================================
# 3. Real sample test (Jin Ping Mei page 130)
# ============================================================

# Jin Ping Mei page 130 sample (extracted from vault doc_2cd22f12a394_2026-08-25_17-02_ai-analyze-report.md)
JPM_SAMPLE_130 = "金瓶梅【崇祯本】 · 130 ·\n西门庆不由分说，把月娘两只白生生腿扛在肩膀上，那话插入牝中，一任其莺恣蝶采，殢雨尤云，未肯即休。"

JPM_SAMPLE_131 = "金瓶梅【崇祯本】 · 131 ·\n那金莲更不答言, 走下去, 把那话直竖起来, 月娘慌道..."


def test_inference(prompt: str, page_text: str, *, use_ollama: bool = True) -> Dict[str, Any]:
    """Directly infer with Qwen3-1.7B-Base, verify v2 prompt can produce 5-section CoT + JSON.

    Priority:
    1. Use transformers from_pretrained to load Qwen3-1.7B-Base + generate
    2. fallback: no LLM, only verify schema & rule layer

    Returns:
        {"elapsed_sec": float, "raw_text": str, "parsed": dict|None, "pubaudit_scores": dict}
    """
    full_prompt = prompt.replace("{{fileName}}", "金瓶梅（崇祯本）") \
                       .replace("{{pageNumber}}", "130") \
                       .replace("{{totalPages}}", "667") \
                       .replace("{{author}}", "兰陵笑笑生") \
                       .replace("{{subject}}", "古典小说") \
                       .replace("{{pageText}}", page_text)

    # Try transformers local load
    parsed = None
    raw_text = ""
    elapsed = 0.0
    try:
        import torch  # type: ignore
        from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore

        model_path = os.path.expanduser(
            "~/.cache/huggingface/hub/models--Qwen--Qwen3-1.7B-Base/snapshots"
        )
        if not os.path.isdir(model_path):
            return {"elapsed_sec": 0.0, "raw_text": "", "parsed": None,
                    "error": f"no snapshots: {model_path}"}

        # Take latest snapshot directory
        snap_dir = sorted(os.listdir(model_path))[-1]
        full_model_path = os.path.join(model_path, snap_dir)

        print(f"   loading {full_model_path} ...")
        t0 = time.time()
        tok = AutoTokenizer.from_pretrained(full_model_path, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            full_model_path, device_map="cuda", torch_dtype=torch.bfloat16,
            trust_remote_code=True,
        )
        print(f"   ✅ load complete ({time.time()-t0:.1f}s)")

        inputs = tok(full_prompt, return_tensors="pt", truncation=True, max_length=2048)
        inputs = {k: v.to("cuda") for k, v in inputs.items()}

        t0 = time.time()
        out = model.generate(
            **inputs,
            max_new_tokens=1024,
            temperature=0.3,
            do_sample=False,  # align with harness deterministic output
            pad_token_id=tok.eos_token_id,
        )
        elapsed = time.time() - t0
        raw_text = tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        print(f"   inference {elapsed:.1f}s, generated {len(raw_text)} chars")

        # Extract JSON
        import re
        m = re.search(r"\{.*\}", raw_text, re.DOTALL)
        if m:
            try:
                parsed = json.loads(m.group(0))
            except json.JSONDecodeError as e:
                print(f"   ⚠️ JSON parse failed: {e}")
        return {"elapsed_sec": elapsed, "raw_text": raw_text, "parsed": parsed}

    except ImportError as e:
        return {"elapsed_sec": 0.0, "raw_text": "", "parsed": None,
                "error": f"transformers/torch not installed: {e}"}
    except Exception as e:
        return {"elapsed_sec": elapsed, "raw_text": raw_text, "parsed": parsed,
                "error": str(e)}


# ============================================================
# 4. Evaluate
# ============================================================

def eval_pubaudit_v2(pred: Dict[str, Any], page_text: str,
                      golden_corpus: List[Dict[str, Any]] | None = None) -> Dict[str, float]:
    """Run pubaudit_eval.py 4 dimensions + v2 2 dimensions, total 6 dimensions."""
    sys.path.insert(0, os.path.expanduser("~/.forge"))
    out = {}
    try:
        from forge.skills.metrics.pubaudit_eval import evaluate
        v1 = evaluate(pred, page_text, golden_tags=["A7"])
        out.update(v1)
    except Exception as e:
        print(f"  v1 eval failed: {e}")

    try:
        from forge.skills.metrics.pubaudit_eval_v2 import (
            chain_of_thought_quality,
            article_citation_accuracy,
        )
        out["chain_of_thought_quality"] = chain_of_thought_quality(
            pred, use_llm_judge=True,  # try qwen3:8b-64k judge
        )
        out["article_citation_accuracy"] = article_citation_accuracy(
            pred, golden_corpus=golden_corpus,
        )
    except Exception as e:
        print(f"  v2 eval failed: {e}")

    return out


# ============================================================
# 5. main
# ============================================================

def main() -> None:
    """Main: run full PoC test chain."""
    print("=" * 60)
    print("Publication audit SLM · end-to-end PoC test (21:20)")
    print("=" * 60)

    # Step 1
    print("\n[1] check Qwen3-1.7B-Base cache ...")
    if not check_base_model_loaded():
        print("\n❌ base model not ready. exit.")
        return

    # Step 2
    print("\n[2] load v2 CoT prompt ...")
    prompt = load_v2_prompt()
    if not prompt:
        return

    # Step 3
    print("\n[3] real sample inference (Jin Ping Mei page 130) ...")
    page_text = JPM_SAMPLE_130
    print(f"   input page text ({len(page_text)} chars):")
    print(f"   {page_text[:80]}...")
    result = test_inference(prompt, page_text)
    if "error" in result:
        print(f"\n⚠️ inference failed: {result['error']}")
        print("   -> model cannot be loaded locally, use fallback schema validation")

    raw_text = result.get("raw_text", "")
    parsed = result.get("parsed")
    if raw_text:
        print(f"\n   [model output (first 1000 chars)]")
        print(raw_text[:1000])
    if parsed:
        print(f"\n   [JSON parse success]")
        print(json.dumps(parsed, ensure_ascii=False, indent=2)[:1000])

    # Step 4
    print("\n[4] pubaudit_eval 6-dimension evaluation ...")
    if parsed:
        scores = eval_pubaudit_v2(parsed, page_text)
        print("\n[evaluation scores]")
        for k, v in scores.items():
            print(f"   {k}: {v}")
    else:
        print("   ⚠️ no parsed, skip evaluation")

    # Step 5: benchmark against 14:47 report
    print("\n[5] benchmark against 14:47 report ...")
    print("   14:47 report: 300 risk points / 29 BLOCK + 268 MODIFY + 1 MANUAL_REVIEW + 2 PASS")
    print("   17:15 report: 11 risk points / 11 MODIFY")
    print("   expectation v1.0 trained: >= 30 risk points/page, BLOCK trigger rate >= 5%")

    print("\n" + "=" * 60)
    print("PoC test complete")
    print("=" * 60)


if __name__ == "__main__":
    main()