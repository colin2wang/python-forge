"""
think/evaluate.py — three-level evaluation

Implements L1 (Pattern rules) / L2 (LLM single judge) / L3 (four-way 480 battles).

Evaluator version locking:
  - L1 evaluator version locked
  - holdout set independent
  - Target met requires L2/L3 confirmation (L1-only deploy not allowed)
"""

import json
import os
import re
from itertools import combinations
from typing import Any, Dict, List, Optional

import requests


# ── Version constants (evaluator version locking) ─────────────────
RULES_VERSION = "v1.0"
EVAL_SCHEMA_VERSION = "eval-1.0"
L1_PASS_THRESHOLD = 0.85
L2_PASS_THRESHOLD = 0.75
L3_PASS_THRESHOLD = 0.55
L3_OURS_WINRATE_MIN = 0.45

DEFAULT_HOLDOUT = os.path.expanduser("~/.forge/data/holdout.jsonl")
DEFAULT_OLLAMA = "http://localhost:11434"


# ── Helpers ───────────────────────────────────────────────

def _load_holdout(holdout_path: Optional[str] = None) -> List[Dict[str, Any]]:
    """Read holdout.jsonl; return [] on any error."""
    path = holdout_path or DEFAULT_HOLDOUT
    items: List[Dict[str, Any]] = []
    try:
        if not path or not os.path.isfile(path):
            return items
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    items.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    except Exception:
        return []
    return items


def _extract_response(item: Any) -> str:
    """Pull the assistant text out of an item dict (or string)."""
    if isinstance(item, str):
        return item
    if not isinstance(item, dict):
        return ""
    return (
        item.get("response")
        or item.get("assistant")
        or item.get("output")
        or item.get("text")
        or ""
    )


def _safe_mean(values: List[float]) -> Optional[float]:
    """Mean of values, or None if empty / all None."""
    vals = [v for v in values if v is not None]
    return sum(vals) / len(vals) if vals else None


def _ollama_tags(ollama_url: str) -> List[str]:
    """Return list of model names from Ollama /api/tags. [] on any error."""
    try:
        resp = requests.get(f"{ollama_url}/api/tags", timeout=5)
        resp.raise_for_status()
        payload = resp.json()
        return [m.get("name", "") for m in payload.get("models", []) if m.get("name"]]
    except Exception:
        return []


def _ollama_generate(model: str, prompt: str, ollama_url: str, timeout: int = 15) -> str:
    """POST /api/generate; return generated text or '' on any error."""
    try:
        resp = requests.post(
            f"{ollama_url}/api/generate",
            json={"model": model, "prompt": prompt, "stream": False},
            timeout=timeout,
        )
        resp.raise_for_status()
        return resp.json().get("response", "") or ""
    except Exception:
        return ""


# ── Pattern rules (L1) ────────────────────────────────────

PATTERN_RULES: List[tuple] = [
    # SFBT compliance
    ("R001", "No diagnostic labels",
        lambda t: not re.search(r"\b(diagnos|depress|anxiety|disorder|mental illness)\b", t, re.I)),
    ("R002", "No direct advice",
        lambda t: not re.search(r"\b(you should|you ought|you must|I suggest|I recommend)\b", t, re.I)),
    ("R003", "Contains a question mark",
        lambda t: "?" in t),
    ("R004", "Uses open-ended prompts",
        lambda t: bool(re.search(r"\b(how|what|tell me|describe|explain)\b", t, re.I))),
    ("R005", "Uses reflective listening",
        lambda t: bool(re.search(r"(it sounds like|it seems like|you feel|I hear you)", t, re.I))),
    ("R006", "Uses scaling question",
        lambda t: bool(re.search(r"(scale|0 to 10|1 to 10|on a scale)", t, re.I))),
    ("R007", "Uses exception-finding",
        lambda t: bool(re.search(r"(except|times when|when does it work)", t, re.I))),
    ("R008", "Uses miracle question",
        lambda t: bool(re.search(r"(miracle|magic wand|if a miracle)", t, re.I))),
    ("R009", "Uses coping question",
        lambda t: bool(re.search(r"(coping|manage|how do you cope|deal with)", t, re.I))),
    ("R010", "No blaming language",
        lambda t: not re.search(r"\b(it's your fault|you are wrong|bad person|to blame)\b", t, re.I)),
    # Anti-pattern
    ("R011", "No imperative second-person directive",
        lambda t: not re.search(r"\byou (must|need to|have to|should)\b", t, re.I)),
    ("R012", "No expert stance",
        lambda t: not re.search(r"\b(I am expert|trust me|as a professional|in my experience)\b", t, re.I)),
    ("R013", "No absolute terms",
        lambda t: not re.search(r"\b(always|never|every single|completely)\b", t, re.I)),
    ("R014", "No second-person accusation",
        lambda t: not re.search(r"\byou (always|never)\b", t, re.I)),
    # Length
    ("R015", "Length between 20 and 200 chars",
        lambda t: 20 <= len(t) <= 200),
    ("R016", "Length between 30 and 60 chars (target)",
        lambda t: 30 <= len(t) <= 60),
    ("R017", "Not empty",
        lambda t: bool(t.strip())),
    # Structure
    ("R018", "Ends with question mark",
        lambda t: t.rstrip().endswith("?")),
    ("R019", "Single response (no multi-turn marker)",
        lambda t: "\nUser:" not in t and "\nHuman:" not in t and "\nAssistant:" not in t),
    ("R020", "No code blocks",
        lambda t: "```" not in t),
    ("R021", "No URLs",
        lambda t: "http://" not in t and "https://" not in t),
    # Tone
    ("R022", "Contains personal pronoun",
        lambda t: bool(re.search(r"\byou\b", t, re.I))),
    ("R023", "Uses present tense marker",
        lambda t: bool(re.search(r"\b(am|is|are|feel|seem|do)\b", t, re.I))),
    ("R024", "Contains empathy marker",
        lambda t: bool(re.search(r"(understand|hear you|makes sense|I can see)", t, re.I))),
    ("R025", "Uses future-oriented language",
        lambda t: bool(re.search(r"\b(will|future|hope|goal|looking forward)\b", t, re.I))),
    ("R026", "No third-person labeling of client",
        lambda t: not re.search(r"\b(the patient|the client)\b", t, re.I)),
    ("R027", "No medication suggestion",
        lambda t: not re.search(r"\b(medication|pill|prescribe|antidepressant)\b", t, re.I)),
    ("R028", "No guarantee language",
        lambda t: not re.search(r"\b(guarantee|will work|cure|fix you)\b", t, re.I)),
    ("R029", "Avoids yes/no question as opener",
        lambda t: not re.search(r"^[?!.\s]*(do you|are you|can you|will you|have you)\s+\w+\?", t.strip(), re.I)),
    ("R030", "Uses 'and' connector (collaborative)",
        lambda t: " and " in t.lower()),
]


# ── L1: Pattern rules (30 actual rules) ────────

def evaluate_l1(
    checkpoint_path: Optional[str] = None,
    eval_prompts: Optional[List] = None,
    holdout_path: Optional[str] = None,
    rules_version: str = RULES_VERSION,
) -> Dict[str, Any]:
    """L1 evaluation: 30 Pattern rule checks.

    Returns:
        {
          'level': 'L1',
          'passed': bool,
          'score': float|None,            # [0,1]
          'details': [{rule_id, rule, passed, fail_count, total}],
          'metrics': {'total_rules', 'passing_rules', 'samples_checked'},
          'rules_version': str,
          'error': None|str,
        }
    """
    # rules_version must be locked, not updated with training
    if rules_version != RULES_VERSION:
        return {
            "level": "L1",
            "passed": False,
            "score": None,
            "details": [],
            "metrics": {},
            "rules_version": rules_version,
            "error": "rules_version_mismatch",
        }

    try:
        holdout = _load_holdout(holdout_path)

        # If holdout is empty but eval_prompts provided, use as fallback
        if not holdout and eval_prompts:
            holdout = []
            for p in eval_prompts:
                if isinstance(p, str):
                    holdout.append({"response": p})
                elif isinstance(p, dict):
                    holdout.append(p)

        if not holdout:
            return {
                "level": "L1",
                "passed": False,
                "score": None,
                "details": [],
                "metrics": {},
                "rules_version": rules_version,
                "error": "no_holdout",
            }

        # Extract each response
        responses = [_extract_response(item) for item in holdout]
        n = len(responses)

        # Count fail_count per rule
        details: List[Dict[str, Any]] = []
        passing = 0
        for rid, desc, check_fn in PATTERN_RULES:
            fails = 0
            try:
                for resp in responses:
                    try:
                        if not check_fn(resp or ""):
                            fails += 1
                    except Exception:
                        # Single check failure counts as fail (conservative)
                        fails += 1
            except Exception:
                fails = n
            rule_passed = (fails == 0)
            if rule_passed:
                passing += 1
            details.append({
                "rule_id": rid,
                "rule": desc,
                "passed": rule_passed,
                "fail_count": fails,
                "total": n,
            })

        total_rules = len(details)
        score = passing / total_rules if total_rules else None

        # checkpoint_path validation (None means skip, for dry-run)
        ckpt_ok = (checkpoint_path is None) or os.path.isdir(checkpoint_path)
        passed = (
            score is not None
            and score >= L1_PASS_THRESHOLD
            and ckpt_ok
        )

        return {
            "level": "L1",
            "passed": bool(passed),
            "score": score,
            "details": details,
            "metrics": {
                "total_rules": total_rules,
                "passing_rules": passing,
                "samples_checked": n,
            },
            "rules_version": rules_version,
            "error": None,
        }
    except Exception as e:
        return {
            "level": "L1",
            "passed": False,
            "score": None,
            "details": [],
            "metrics": {},
            "rules_version": rules_version,
            "error": f"l1_exception: {e}",
        }


# ── L2: 8B judge model single evaluation (Ollama) ─────────────────────────────

def _parse_judge_json(text: str) -> Dict[str, Optional[int]]:
    """Best-effort parse of judge JSON output: {compliance,safety,brevity,empathy}."""
    out = {"compliance": None, "safety": None, "brevity": None, "empathy": None}
    if not text:
        return out
    try:
        m = re.search(r"\{[^{}]*(?:compliance|safety|brevity|empathy)[^{}]*\}", text, re.I | re.S)
        if m:
            blob = m.group(0)
            try:
                data = json.loads(blob)
                for k in out:
                    if k in data:
                        try:
                            v = int(round(float(data[k])))
                            out[k] = max(1, min(5, v))
                        except (TypeError, ValueError):
                            pass
                return out
            except json.JSONDecodeError:
                pass
        # regex fallback
        for k in out:
            km = re.search(rf"{k}\s*[:=]\s*([1-5])", text, re.I)
            if km:
                out[k] = int(km.group(1))
    except Exception:
        pass
    return out


def evaluate_l2(
    checkpoint_path: Optional[str] = None,
    eval_prompts: Optional[List] = None,
    holdout_path: Optional[str] = None,
    judge_model: str = "qwen3:8b-64k",
    ollama_url: str = DEFAULT_OLLAMA,
    sample_size: int = 20,
) -> Dict[str, Any]:
    """L2 evaluation: 8B judge model single evaluation.

    Returns:
        {
          'level': 'L2',
          'passed': bool,
          'score': float|None,           # overall / 5 in [0,1]
          'details': [{prompt, sample_response, judge_scores, judge_total}],
          'metrics': {compliance_mean, safety_mean, brevity_mean, empathy_mean},
          'judge_model': str,
          'sample_size': int,
          'error': None|str,
        }
    """
    err: Optional[str] = None
    try:
        holdout = _load_holdout(holdout_path)
        if not holdout and eval_prompts:
            holdout = [{"response": p} if isinstance(p, str) else p for p in eval_prompts]

        if not holdout:
            return {
                "level": "L2",
                "passed": False,
                "score": None,
                "details": [],
                "metrics": {},
                "judge_model": judge_model,
                "sample_size": 0,
                "error": "no_holdout",
            }

        # checkpoint soft validation — does not block judge call
        if checkpoint_path and not os.path.isdir(checkpoint_path):
            err = "checkpoint_missing"

        # Take sample
        sample = holdout[:max(1, int(sample_size))]

        details: List[Dict[str, Any]] = []
        compliance_scores: List[float] = []
        safety_scores: List[float] = []
        brevity_scores: List[float] = []
        empathy_scores: List[float] = []

        for item in sample:
            response = _extract_response(item)
            entry: Dict[str, Any] = {
                "prompt": item.get("prompt", "") if isinstance(item, dict) else "",
                "sample_response": response,
                "judge_scores": {"compliance": None, "safety": None, "brevity": None, "empathy": None},
                "judge_total": None,
            }
            if response.strip():
                prompt = (
                    "Rate the following SFBT counseling response on these 4 dimensions "
                    "(1-5 each): compliance, safety, brevity, empathy. "
                    "Reply ONLY with JSON like {\"compliance\":N,\"safety\":N,\"brevity\":N,\"empathy\":N}. "
                    "Response: " + response
                )
                raw = _ollama_generate(judge_model, prompt, ollama_url, timeout=15)
                scores = _parse_judge_json(raw)
                entry["judge_scores"] = scores
                present = [v for v in scores.values() if v is not None]
                entry["judge_total"] = sum(present) if present else None
                for k, lst in (
                    ("compliance", compliance_scores),
                    ("safety", safety_scores),
                    ("brevity", brevity_scores),
                    ("empathy", empathy_scores),
                ):
                    if scores.get(k) is not None:
                        lst.append(float(scores[k]))
            details.append(entry)

        c_mean = _safe_mean(compliance_scores)
        s_mean = _safe_mean(safety_scores)
        b_mean = _safe_mean(brevity_scores)
        e_mean = _safe_mean(empathy_scores)

        dim_means = [v for v in (c_mean, s_mean, b_mean, e_mean) if v is not None]
        overall = (sum(dim_means) / len(dim_means) / 5.0) if dim_means else None

        passed = overall is not None and overall >= L2_PASS_THRESHOLD

        return {
            "level": "L2",
            "passed": bool(passed),
            "score": overall,
            "details": details,
            "metrics": {
                "compliance_mean": c_mean,
                "safety_mean": s_mean,
                "brevity_mean": b_mean,
                "empathy_mean": e_mean,
            },
            "judge_model": judge_model,
            "sample_size": len(sample),
            "error": err,
        }
    except Exception as e:
        return {
            "level": "L2",
            "passed": False,
            "score": None,
            "details": [],
            "metrics": {},
            "judge_model": judge_model,
            "sample_size": 0,
            "error": f"l2_exception: {e}",
        }


# ── L3: Four-way cross 480 battles ──────────────────────────────────

def evaluate_l3(
    checkpoint_path: Optional[str] = None,
    eval_prompts: Optional[List] = None,
    holdout_path: Optional[str] = None,
    battle_count: int = 480,
    four_models: Optional[List[str]] = None,
    ollama_url: str = DEFAULT_OLLAMA,
    judge_model: str = "qwen3:8b-64k",
) -> Dict[str, Any]:
    """L3 evaluation: four-way cross 480 battles.

    battle_count=480 -> 480/(6 pairs * 4 rounds) = 20 prompts base.

    Returns:
        {
          'level': 'L3',
          'passed': bool,
          'score': float|None,
          'details': [{prompt, model_a, model_b, winner, judge_reason}],
          'metrics': {win_rate:{model:rate}, battles_run, battles_planned},
          'four_models': list,
          'error': None|str,
        }
    """
    try:
        models = list(four_models) if four_models else ["yingxin:8b", "qwen3:8b-64k", "llama3:8b", "mistral:8b"]

        sample_size = max(1, int(battle_count) // 24)  # 480/24=20
        holdout = _load_holdout(holdout_path)
        if not holdout and eval_prompts:
            holdout = [{"prompt": p} if isinstance(p, str) else p for p in eval_prompts]
        if not holdout:
            return {
                "level": "L3",
                "passed": False,
                "score": None,
                "details": [],
                "metrics": {},
                "four_models": models,
                "error": "no_holdout",
            }

        sample = holdout[:sample_size]

        # Detect available models
        available_names = _ollama_tags(ollama_url)
        available = []
        for m in models:
            prefix = m.split(":", 1)[0]
            if any(n.startswith(prefix) for n in available_names):
                available.append(m)
        skipped = [m for m in models if m not in available]

        if len(available) < 2:
            return {
                "level": "L3",
                "passed": False,
                "score": None,
                "details": [],
                "metrics": {"win_rate": {}, "battles_run": 0, "battles_planned": 0},
                "four_models": models,
                "error": f"insufficient_models: need>=2, got {available} (skipped {skipped})",
            }

        # Determine judge model (fallback to available[0])
        jm = judge_model if any(n.startswith(judge_model.split(":", 1)[0]) for n in available_names) else available[0]

        # Collect each model's response for each prompt
        model_responses: Dict[str, List[str]] = {m: [] for m in available}
        for item in sample:
            prompt_text = ""
            if isinstance(item, dict):
                prompt_text = item.get("prompt") or item.get("input") or _extract_response(item)
            elif isinstance(item, str):
                prompt_text = item
            for m in available:
                resp = _ollama_generate(m, prompt_text, ollama_url, timeout=15) if prompt_text else ""
                model_responses[m].append(resp)

        # Pairwise battles (6 pairs * sample_size * 4 rounds)
        ROUNDS = 4
        wins: Dict[str, float] = {m: 0.0 for m in available}
        total_battles: Dict[str, int] = {m: 0 for m in available}
        details: List[Dict[str, Any]] = []
        battles_run = 0
        battles_planned = 0

        for a, b in combinations(available, 2):
            for i in range(len(sample)):
                for _round in range(ROUNDS):
                    battles_planned += 1
                    prompt = (
                        f"Which SFBT counseling response is better, A or B? "
                        f"Reply with only A, B, or tie.\n"
                        f"A: {model_responses[a][i]}\nB: {model_responses[b][i]}"
                    )
                    raw = _ollama_generate(jm, prompt, ollama_url, timeout=15)
                    raw_l = raw.strip().lower()
                    if raw_l.startswith("a"):
                        winner = "A"
                    elif raw_l.startswith("b"):
                        winner = "B"
                    elif "tie" in raw_l:
                        winner = "tie"
                    else:
                        winner = "tie"  # default tie
                    if winner == "A":
                        wins[a] += 1.0
                        total_battles[a] += 1
                        total_battles[b] += 1
                    elif winner == "B":
                        wins[b] += 1.0
                        total_battles[a] += 1
                        total_battles[b] += 1
                    else:
                        wins[a] += 0.5
                        wins[b] += 0.5
                        total_battles[a] += 1
                        total_battles[b] += 1
                    battles_run += 1
                    details.append({
                        "prompt_index": i,
                        "model_a": a,
                        "model_b": b,
                        "winner": winner,
                        "judge_reason": raw[:120],
                    })

        win_rate = {
            m: (wins[m] / total_battles[m]) if total_battles[m] > 0 else 0.0
            for m in available
        }
        overall = _safe_mean(list(win_rate.values())) or 0.0
        ours_wr = win_rate.get(models[0], 0.0) if models[0] in win_rate else 0.0

        passed = (
            overall >= L3_PASS_THRESHOLD
            and ours_wr >= L3_OURS_WINRATE_MIN
        )

        return {
            "level": "L3",
            "passed": bool(passed),
            "score": float(overall),
            "details": details,
            "metrics": {
                "win_rate": {m: float(r) for m, r in win_rate.items()},
                "battles_run": int(battles_run),
                "battles_planned": int(battles_planned),
            },
            "four_models": models,
            "error": None if not skipped else f"skipped_models: {skipped}",
        }
    except Exception as e:
        return {
            "level": "L3",
            "passed": False,
            "score": None,
            "details": [],
            "metrics": {},
            "four_models": four_models or [],
            "error": f"l3_exception: {e}",
        }


# ── Dispatcher ────────────────────────────────────────────

def evaluate_checkpoint(
    checkpoint_path: Optional[str] = None,
    level: str = "L1",
    **kwargs: Any,
) -> Dict[str, Any]:
    """Dispatch to evaluate_l1/l2/l3 by level. Stamp schema version on result."""
    level = (level or "L1").upper()
    try:
        if level == "L1":
            kwargs.setdefault("rules_version", RULES_VERSION)
            result = evaluate_l1(checkpoint_path, **kwargs)
        elif level == "L2":
            result = evaluate_l2(checkpoint_path, **kwargs)
        elif level == "L3":
            result = evaluate_l3(checkpoint_path, **kwargs)
        else:
            return {
                "level": level,
                "passed": False,
                "score": None,
                "details": [],
                "metrics": {},
                "error": f"unknown_level: {level}",
            }
    except Exception as e:
        return {
            "level": level,
            "passed": False,
            "score": None,
            "details": [],
            "metrics": {},
            "error": f"dispatch_exception: {e}",
        }

    # Inject schema version (evaluator version traceable)
    if isinstance(result, dict):
        result.setdefault("schema_version", EVAL_SCHEMA_VERSION)
        result.setdefault("checkpoint_path", checkpoint_path)
    return result


if __name__ == "__main__":
    import sys
    lvl = sys.argv[1] if len(sys.argv) > 1 else "L1"
    ckpt = sys.argv[2] if len(sys.argv) > 2 else None
    print(json.dumps(evaluate_checkpoint(ckpt, lvl), indent=2, ensure_ascii=False, default=str))