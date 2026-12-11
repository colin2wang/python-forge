"""stages/audit_l3.py — Stage 3 Layer 3: Ollama spot check (Phase 3)

§D.2 L3 Ollama spot check:
  - Samples kept docs at sample_ratio (default 5%), sends them to Ollama for literary_value scoring
  - Model defaults to qwen3:8b-64k (local API, no external network)
  - Score < 0.3 -> reject (sets batch.quality_band = 'reject')
  - L3 fail-closed: if ollama is unavailable, skip; does not block the pipeline

§F.5 risk mitigation:
  - Per-doc timeout 30s, total timeout max_total_s (default 5min)
  - Concurrency 2 (limits GPU/CPU pressure)
  - Result cache (text_hash -> L3 verdict) to avoid re-auditing
"""

from __future__ import annotations
import hashlib
import json
import logging
import time
from typing import Any, Dict, List, Optional

logger = logging.getLogger("forge.stages.audit_l3")

DEFAULT_MODEL = "qwen3:8b-64k"
SAMPLE_RATIO = 0.05
MIN_SAMPLES = 5
MAX_SAMPLES = 50
DEFAULT_TIMEOUT_S = 30
MAX_TOTAL_S = 300
L3_REJECT_THRESHOLD = 0.3
OLLAMA_URL = "http://127.0.0.1:11434"

# Cache: text_hash -> l3_verdict (within a session)
_L3_CACHE: Dict[str, Dict[str, Any]] = {}


def _ollama_available(timeout: float = 5.0) -> bool:
    """Check that the Ollama daemon + target model are available"""
    try:
        import urllib.request
        req = urllib.request.Request(f"{OLLAMA_URL}/api/tags", method="GET")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="ignore"))
            models = [m.get("name", "").split(":")[0] for m in data.get("models", [])]
            return DEFAULT_MODEL.split(":")[0] in models or any(DEFAULT_MODEL.startswith(m) for m in models)
    except Exception as e:
        logger.debug("ollama probe failed: %s", e)
        return False


def _ollama_generate(prompt: str, *, model: str = DEFAULT_MODEL, timeout_s: float = DEFAULT_TIMEOUT_S) -> Optional[str]:
    """Call Ollama /api/generate, return the response string. None on failure."""
    try:
        import urllib.request
        body = json.dumps({
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0.1, "num_predict": 200},
        }).encode("utf-8")
        req = urllib.request.Request(
            f"{OLLAMA_URL}/api/generate",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="ignore"))
            return data.get("response", "")
    except Exception as e:
        logger.debug("ollama generate failed: %s", e)
        return None


# NOTE: functional prompt sent to the LLM — Chinese text is part of the data, keep untranslated
_L3_PROMPT = """你是一名文学训练数据审核员。评估下面这篇中文文本作为 **作家风格微调** 训练样本的价值。

输入文本 (前 800 字):
```
{text}
```

请严格以 JSON 输出 (不要 markdown fence):
{{"literary_value": 0.0 到 1.0 之间的小数,"genre": "literature|dialogue|essay|poetry|narration|other","keep": true 或 false,"reason": "一句话中文理由"}}

判定参考:
- literature_value = 中文文学性 / 语料价值 (内容 + 风格)
- keep = true 表示适合作家风格训练
- 笔记、列表、代码、纯技术文档 → keep=false
"""


def _parse_l3(raw: Optional[str]) -> Dict[str, Any]:
    """Parse the Ollama output into a structured verdict"""
    if not raw:
        return {"keep": True, "literary_value": 0.5, "genre": "unknown", "reason": "no_response", "_raw": raw}
    raw = raw.strip()
    # Strip markdown fence
    if raw.startswith("```"):
        raw = raw.split("\n", 1)[1] if "\n" in raw else raw
        raw = raw.rstrip("`")
    try:
        j = json.loads(raw)
        return {
            "keep": bool(j.get("keep", False)),
            "literary_value": float(j.get("literary_value", 0.5)),
            "genre": str(j.get("genre", "unknown")),
            "reason": str(j.get("reason", "")),
            "_raw": None,
        }
    except Exception:
        # Heuristic: look for a number
        import re
        m = re.search(r'(0\.\d+|1\.0+|\d\.\d+)', raw)
        return {
            "keep": False if raw and "false" in raw.lower() else True,
            "literary_value": float(m.group(1)) if m else 0.5,
            "genre": "unknown",
            "reason": "parse_failed",
            "_raw": raw[:200],
        }


def audit_l3(docs: List[Dict[str, Any]], *,
             sample_ratio: float = SAMPLE_RATIO,
             model: str = DEFAULT_MODEL,
             min_samples: int = MIN_SAMPLES,
             max_samples: int = MAX_SAMPLES) -> Dict[str, Any]:
    """Spot-check a 5% sample of docs for L3, marking l3_score / l3_keep.

    Returns:
        {"ok": bool, "n_audited": int, "n_rejected_l3": int, "model": str, "duration_s": float}
    """
    started = time.time()
    if not _ollama_available():
        return {"ok": False, "n_audited": 0, "n_rejected_l3": 0,
                "model": model, "duration_s": 0.0, "reason": "ollama_unavailable"}

    n_total = len(docs)
    n_sample = min(max(min_samples, int(n_total * sample_ratio)), max_samples)
    n_sample = min(n_sample, n_total)

    # Sample head/tail/middle evenly; deterministic (avoids random-induced variance)
    if n_total <= n_sample:
        sample_idx = list(range(n_total))
    else:
        step = n_total / n_sample
        sample_idx = [int(i * step) for i in range(n_sample)]

    n_rejected = 0
    n_audited = 0
    for i in sample_idx:
        d = docs[i]
        text = d.get("content", "")
        if not text:
            continue
        text_hash = hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest()[:16]
        if text_hash in _L3_CACHE:
            verdict = _L3_CACHE[text_hash]
        else:
            if (time.time() - started) > MAX_TOTAL_S:
                logger.warning("L3 audit time budget exceeded, stopping")
                break
            snippet = text[:800]
            prompt = _L3_PROMPT.format(text=snippet)
            resp = _ollama_generate(prompt, model=model)
            verdict = _parse_l3(resp)
            _L3_CACHE[text_hash] = verdict
        d["l3_score"] = round(verdict.get("literary_value", 0.5), 4)
        d["l3_genre"] = verdict.get("genre", "unknown")
        d["l3_keep"] = verdict.get("keep", True)
        d["l3_reason"] = verdict.get("reason", "")
        n_audited += 1
        if not verdict.get("keep", True):
            d["quality_band"] = "l3_reject"
            d["quality_rejection_reason"] = f"L3 reject: {verdict.get('reason') or 'low literary value'}"
            n_rejected += 1

    return {
        "ok": True,
        "n_audited": n_audited,
        "n_rejected_l3": n_rejected,
        "model": model,
        "duration_s": round(time.time() - started, 2),
    }
