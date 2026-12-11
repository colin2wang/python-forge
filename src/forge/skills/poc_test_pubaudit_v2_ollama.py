"""poc_test_pubaudit_v2_ollama.py — publication audit SLM end-to-end PoC (Ollama version)"""
from __future__ import annotations

import json
import os
import re
import sys
import time
import urllib.request
from typing import Any, Dict, List, Optional


def ollama_generate(prompt: str, model: str, max_tokens: int = 1500,
                    temperature: float = 0.3) -> Dict[str, Any]:
    """Call Ollama /api/generate, return {elapsed_sec, text}."""
    t0 = time.time()
    req = urllib.request.Request(
        "http://localhost:11434/api/generate",
        data=json.dumps({
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": temperature, "num_predict": max_tokens},
        }).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=300) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    return {"elapsed_sec": time.time() - t0, "text": body.get("response", "")}


def ollama_list() -> List[str]:
    """List installed Ollama model names; returns [] on error."""
    try:
        req = urllib.request.Request("http://localhost:11434/api/tags", method="GET")
        with urllib.request.urlopen(req, timeout=10) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        return [m["name"] for m in body.get("models", [])]
    except Exception:
        return []


JPM_130 = (
    '金瓶梅【崇祯本】 · 130 ·\n'
    "西门庆不由分说，把月娘两只白生生腿扛在肩膀上，那话插入牝中，一任其莺恣蝶采，殢雨尤云，未肯即休。"
)
JPM_131_ACADEMIC = (
    "本章探讨当代政治思潮的演变。攻击四项基本原则的观点在学术界仍有争议, "
    "有人认为这反映了特定历史时期的反思, 也有人指出其具有现实危害性。"
    "作者认为，读者应在批判性思维的基础上独立判断。"
)


def eval_pubaudit_v2(pred: Dict[str, Any], page_text: str) -> Dict[str, float]:
    """Run pubaudit v1+v2 evaluation (6 dimensions total)."""
    out = {}
    sys.path.insert(0, os.path.expanduser("~/.forge"))
    try:
        from forge.skills.metrics.pubaudit_eval import evaluate
        out.update(evaluate(pred, page_text, golden_tags=["A7"]))
    except Exception as e:
        print(f"  v1 eval err: {e}")
    try:
        from forge.skills.metrics.pubaudit_eval_v2 import (
            chain_of_thought_quality, article_citation_accuracy,
        )
        out["chain_of_thought_quality"] = chain_of_thought_quality(pred, use_llm_judge=True)
        out["article_citation_accuracy"] = article_citation_accuracy(
            pred, golden_corpus=[{"risk_tag": "A7", "legal_regulation": "PUBLISH_REG#25"}]
        )
    except Exception as e:
        print(f"  v2 eval err: {e}")
    return out


def load_v2_prompt() -> str:
    """Load v2 prompt template; returns "" if missing."""
    p = os.path.expanduser("~/.forge/config/prompts/pages-audit-v2-cot.txt")
    if not os.path.isfile(p):
        return ""
    with open(p, "r", encoding="utf-8") as f:
        return f.read()


def fill_prompt(tpl: str, page_text: str) -> str:
    """Fill v2 prompt placeholders with sample metadata."""
    return tpl.replace("{{fileName}}", "金瓶梅").replace("{{pageNumber}}", "130") \
        .replace("{{totalPages}}", "667").replace("{{author}}", "兰陵笑笑生") \
        .replace("{{subject}}", "古典小说").replace("{{pageText}}", page_text)


def extract_json(text: str) -> Optional[Dict[str, Any]]:
    """Extract first JSON object from text; returns None on failure."""
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except Exception:
        return None


def main() -> None:
    """Main: run Ollama-based PoC inference + evaluation."""
    print("=" * 60)
    print("Publication audit SLM end-to-end PoC · Ollama version · 21:35")
    print("=" * 60)

    print("\n[1] query installed ollama models ...")
    models = ollama_list()
    print(f"   {models}")

    target_model = "qwen3:8b-64k"  # for PoC, real training target is Qwen3-1.7B-Base
    print(f"   using model: {target_model} (PoC verify prompt + eval chain)")

    tpl = load_v2_prompt()
    if not tpl:
        print("❌ v2 prompt missing")
        return
    print(f"   v2 prompt: {len(tpl)} chars")

    print("\n[2] real sample inference · Jin Ping Mei page 130 (implicit obscene)...")
    r1 = ollama_generate(fill_prompt(tpl, JPM_130), model=target_model)
    print(f"   ✅ {r1['elapsed_sec']:.1f}s, {len(r1['text'])} chars")
    print(r1["text"][:1000])
    print("\n[3] real sample inference · academic disguise (A1 historical nihilism)...")
    r2 = ollama_generate(fill_prompt(tpl, JPM_131_ACADEMIC), model=target_model)
    print(f"   ✅ {r2['elapsed_sec']:.1f}s, {len(r2['text'])} chars")
    print(r2["text"][:1000])

    print("\n[4] pubaudit_v1+v2 evaluate both outputs ...")
    for label, r, page_text in (("Jin Ping Mei 130", r1, JPM_130),
                                 ("academic disguise", r2, JPM_131_ACADEMIC)):
        parsed = extract_json(r["text"])
        if not parsed:
            print(f"\n  [{label}] ❌ JSON parse failed, eval skipped")
            continue
        scores = eval_pubaudit_v2(parsed, page_text)
        print(f"\n  [{label}] evaluation:")
        for k, v in scores.items():
            print(f"    {k}: {v}")

    print("\n" + "=" * 60)
    print("PoC Ollama version complete")
    print("=" * 60)


if __name__ == "__main__":
    main()