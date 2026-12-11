"""Multi-judge evaluation for Forge.

Calls 4 cloud LLM judges (DeepSeek V4 Pro, MiniMax M2.7, Kimi K2.6, MiMo v2-flash)
in parallel, returns per-judge scores + aggregate (mean / consistency).
"""

from __future__ import annotations

import json
import os
import random
import statistics
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

# Fallback: load keys from ~/.forge/.judge_env when the systemd env has none
_ENV_FILE = os.path.expanduser("~/.forge/.judge_env")
if not os.environ.get("DEEPSEEK_KEY") and os.path.isfile(_ENV_FILE):
    try:
        for _line in open(_ENV_FILE):
            _line = _line.strip()
            if _line and not _line.startswith("#") and "=" in _line:
                _k, _v = _line.split("=", 1)
                os.environ.setdefault(_k.strip(), _v.strip())
    except Exception:
        pass

from typing import Callable
from forge.skills.metrics.deepseek_model import get_deepseek_model

_TIMEOUT = 180


def _post_json(url: str, headers: dict, payload: dict, timeout: int = _TIMEOUT) -> dict:
    """POST a JSON payload and return the parsed response."""
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _extract_json_object(text: str) -> dict | None:
    """Best-effort JSON object extraction from a judge response."""
    if not text:
        return None
    # Try direct parse.
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else None
    except Exception:
        pass
    # Try fenced ```json ... ```.
    if "```" in text:
        for fence in text.split("```"):
            chunk = fence.strip()
        # Rebuild: scan for the first {...} block.
    # Scan for the first balanced JSON object.
    start = text.find("{")
    while start != -1:
        depth = 0
        for end in range(start, len(text)):
            ch = text[end]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    candidate = text[start:end + 1]
                    try:
                        obj = json.loads(candidate)
                        return obj if isinstance(obj, dict) else None
                    except Exception:
                        break
        start = text.find("{", start + 1)
    return None


def _backoff_seconds(attempt: int, retry_after: str | None = None) -> float:
    """Backoff time: prefer the Retry-After header, else exponential backoff +
    jitter (capped at 30s)."""
    if retry_after:
        try:
            return max(1.0, float(retry_after))
        except (ValueError, TypeError):
            pass
    base = min(2 ** attempt, 30)  # 1, 2, 4 ... capped at 30s
    return base + random.uniform(0, base * 0.5)


def _retry(call: Callable[[], str | None], retries: int = 2) -> str | None:
    """Retry a judge call; only retries 429 / 5xx, returns None otherwise."""
    last_err: Exception | None = None
    for attempt in range(retries + 1):
        try:
            result = call()
            if result is not None:
                return result
            return None  # missing key etc -> retrying is pointless
        except urllib.error.HTTPError as exc:
            last_err = exc
            code = exc.code
            # Only retry on 429 / 5xx; retrying 4xx (out of credit / auth / bad
            # params) is pointless
            if code != 429 and not (500 <= code < 600):
                break
            if attempt < retries:
                retry_after = exc.headers.get("Retry-After") if exc.headers else None
                time.sleep(_backoff_seconds(attempt, retry_after))
        except Exception as exc:  # noqa: BLE001 - we want to swallow + retry
            last_err = exc
            if attempt < retries:
                time.sleep(_backoff_seconds(attempt))
    if last_err is not None:
        print(f"[multi_judge] retry exhausted: {last_err}")
    return None


def call_deepseek(messages: list[dict], max_tokens: int = 1024, retries: int = 2) -> str | None:
    """Call the DeepSeek judge (Anthropic-compatible Messages API)."""
    key = os.environ.get("DEEPSEEK_KEY")
    if not key:
        return None
    payload = {
        "model": get_deepseek_model(),
        "max_tokens": max_tokens,
        "messages": messages,
    }
    headers = {
        "x-api-key": key,
        "Content-Type": "application/json",
        "anthropic-version": "2023-06-01",
    }

    def _do() -> str | None:
        """One blocking request to the judge API; returns extracted text or None."""
        resp = _post_json("https://api.deepseek.com/anthropic/v1/messages", headers, payload)
        # Anthropic Messages API shape: content may be [thinking, text] multi-block.
        if isinstance(resp, dict) and resp.get("content"):
            for block in resp["content"]:
                if isinstance(block, dict) and block.get("type") == "text" and "text" in block:
                    return block["text"]
            block = resp["content"][0]
            if isinstance(block, dict) and "text" in block:
                return block["text"]
        return json.dumps(resp)

    return _retry(_do, retries=retries)


def call_minimax(messages: list[dict], max_tokens: int = 1024, retries: int = 2) -> str | None:
    """Call the MiniMax judge (Anthropic-compatible Messages API)."""
    key = os.environ.get("MINIMAX_KEY")
    if not key:
        return None
    payload = {
        "model": "MiniMax-M2.7",
        "max_tokens": max_tokens,
        "messages": messages,
    }
    headers = {
        "x-api-key": key,
        "Content-Type": "application/json",
    }

    def _do() -> str | None:
        """One blocking request to the judge API; returns extracted text or None."""
        resp = _post_json("https://api.minimaxi.com/anthropic/v1/messages", headers, payload)
        # Anthropic Messages API shape: content may be [thinking, text] multi-block; find type=="text".
        if isinstance(resp, dict) and resp.get("content"):
            for block in resp["content"]:
                if isinstance(block, dict) and block.get("type") == "text" and "text" in block:
                    return block["text"]
            block = resp["content"][0]
            if isinstance(block, dict) and "text" in block:
                return block["text"]
        return json.dumps(resp)

    return _retry(_do, retries=retries)


def call_kimi(messages: list[dict], max_tokens: int = 1024, retries: int = 2) -> str | None:
    """Call the Kimi judge (OpenAI-compatible Chat Completions API)."""
    key = os.environ.get("KIMI_KEY")
    if not key:
        return None
    payload = {
        "model": "kimi-k2.6",
        "messages": messages,
        "max_tokens": max_tokens,
    }
    headers = {
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
    }

    def _do() -> str | None:
        """One blocking request to the judge API; returns the first choice's content."""
        resp = _post_json("https://api.moonshot.cn/v1/chat/completions", headers, payload)
        return resp["choices"][0]["message"]["content"]

    return _retry(_do, retries=retries)


def call_mimo(messages: list[dict], max_tokens: int = 1024, retries: int = 2) -> str | None:
    """Call the MiMo judge (OpenAI-compatible Chat Completions API, JSON mode)."""
    key = os.environ.get("MIMO_KEY")
    if not key:
        return None
    payload = {
        "model": "mimo-v2.5",
        "messages": messages,
        "max_tokens": max_tokens,
        "response_format": {"type": "json_object"},
    }
    headers = {
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
    }

    def _do() -> str | None:
        """One blocking request to the judge API; returns the first choice's content."""
        resp = _post_json("https://api.xiaomimimo.com/v1/chat/completions", headers, payload)
        return resp["choices"][0]["message"]["content"]

    return _retry(_do, retries=retries)


JUDGES: dict[str, Callable[[list[dict], int, int], str | None]] = {
#     "deepseek": call_deepseek,  # disabled 2026-09-27 stop DeepSeek teamwide
    "minimax": call_minimax,
    # "kimi": call_kimi,  # disabled 2026-09-01: account out of credit (exceeded_current_quota_error), 429 always fails; re-enable after top-up
    "mimo": call_mimo,
}


SYSTEM_PROMPT_TEMPLATE = (
    "You are a strict evaluator of Chinese short-form drama scripts. "
    "Score the given text on the following dimensions: {dims}. "
    'Each score is an integer 1-10. Return ONLY valid JSON in this shape: '
    '{{"scores": {{"<dim>": <int>, ...}}, '
    '"dimension_reasoning": {{"<dim>": "<why this score: cite specific evidence from the text>", ...}}, '
    '"evaluation_process": "<full reasoning chain: what criteria you applied per dimension, what you observed, how you arrived at each score>"}}.'
)


def _build_messages(text: str, dimensions: list[str]) -> list[dict]:
    """Build the judge message list for a text + dimensions combination."""
    dims_str = ", ".join(dimensions)
    return [
        {"role": "system", "content": SYSTEM_PROMPT_TEMPLATE.format(dims=dims_str)},
        {"role": "user", "content": f"Evaluate the following text:\n\n{text}"},
    ]


def _judge_scores(judge_name: str, judge_fn: Callable, text: str, dimensions: list[str]) -> dict | None:
    """Run one judge and parse its scores; returns an error entry on parse failure."""
    raw = judge_fn(_build_messages(text, dimensions), max_tokens=4096)
    if raw is None:
        return None
    parsed = _extract_json_object(raw)
    if not parsed or "scores" not in parsed or not isinstance(parsed["scores"], dict):
        return {"judge": judge_name, "raw": raw, "scores": None, "reasoning": None, "error": "parse_failed"}
    scores = {dim: parsed["scores"].get(dim) for dim in dimensions}
    return {
        "judge": judge_name,
        "scores": scores,
        "reasoning": parsed.get("reasoning", ""),
        "dimension_reasoning": parsed.get("dimension_reasoning", {}),
        "evaluation_process": parsed.get("evaluation_process", ""),
    }


def judge_multi(
    text: str,
    dimensions: list[str],
    judges: list[str] | None = None,
) -> dict:
    """Run multiple judges and aggregate.

    Args:
        text: Script / passage to evaluate.
        dimensions: List of dimension names (e.g. ["hook_strength", "twist_logic"]).
        judges: Judge names to use. Defaults to all 4.

    Returns:
        {
          "per_judge": [{"judge": "deepseek", "scores": {...}, "reasoning": "..."}, ...],
          "mean": {dim: float, ...},
          "consistency": {dim: float variance, ...},
          "n_judges": int,
          "dimensions": [...],
        }
    """
    if judges is None:
        judges = list(JUDGES.keys())

    results: list[dict] = []
    with ThreadPoolExecutor(max_workers=max(1, len(judges))) as pool:
        futures = {
            pool.submit(_judge_scores, name, JUDGES[name], text, dimensions): name
            for name in judges
            if name in JUDGES
        }
        for fut in as_completed(futures):
            res = fut.result()
            if res is not None:
                results.append(res)

    # Aggregate per dimension.
    per_dim_values: dict[str, list[float]] = {dim: [] for dim in dimensions}
    for entry in results:
        scores = entry.get("scores") or {}
        for dim in dimensions:
            val = scores.get(dim)
            if isinstance(val, (int, float)):
                per_dim_values[dim].append(float(val))

    mean: dict[str, float | None] = {}
    consistency: dict[str, float | None] = {}
    for dim, vals in per_dim_values.items():
        if vals:
            mean[dim] = round(statistics.fmean(vals), 3)
            consistency[dim] = round(statistics.pvariance(vals), 3) if len(vals) > 1 else 0.0
        else:
            mean[dim] = None
            consistency[dim] = None

    return {
        "per_judge": results,
        "mean": mean,
        "consistency": consistency,
        "n_judges": len(results),
        "dimensions": dimensions,
    }


def save_evaluation_log(result: dict, text: str, task_id: str = "short_drama", db_path: str | None = None) -> int:
    """Persist the multi-judge evaluation result (including reasoning) to the DB,
    for training Forge's evaluation capability.

    Persisted content: each judge's scores + dimension_reasoning (per-dimension
    judgment basis) + evaluation_process (full reasoning chain).
    """
    import sqlite3
    if db_path is None:
        db_path = os.path.expanduser("~/.forge/experience.db")
    ts = time.strftime("%Y-%m-%dT%H:%M:%S")
    conn = sqlite3.connect(db_path)
    try:
        conn.execute("""CREATE TABLE IF NOT EXISTS evaluation_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ts TEXT,
            task_id TEXT,
            text TEXT,
            dimensions TEXT,
            judge TEXT,
            scores TEXT,
            dimension_reasoning TEXT,
            evaluation_process TEXT,
            mean TEXT,
            consistency TEXT
        )""")
        n = 0
        for entry in result.get("per_judge", []):
            conn.execute(
                "INSERT INTO evaluation_logs (ts, task_id, text, dimensions, judge, scores, dimension_reasoning, evaluation_process, mean, consistency) "
                "VALUES (?,?,?,?,?,?,?,?,?,?)",
                (
                    ts, task_id, text,
                    json.dumps(result.get("dimensions", []), ensure_ascii=False),
                    entry.get("judge"),
                    json.dumps(entry.get("scores") or {}, ensure_ascii=False),
                    json.dumps(entry.get("dimension_reasoning") or {}, ensure_ascii=False),
                    entry.get("evaluation_process") or "",
                    json.dumps(result.get("mean") or {}, ensure_ascii=False),
                    json.dumps(result.get("consistency") or {}, ensure_ascii=False),
                ),
            )
            n += 1
        conn.commit()
        return n
    finally:
        conn.close()


if __name__ == "__main__":  # quick sanity check (no network)
    print(json.dumps({
        "module": "multi_judge",
        "judges": list(JUDGES.keys()),
        "env_keys_needed": ["DEEPSEEK_KEY", "MINIMAX_KEY", "KIMI_KEY", "MIMO_KEY"],
    }, indent=2))