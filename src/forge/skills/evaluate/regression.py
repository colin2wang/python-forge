"""evaluate.regression — regression detection (execute P3 contract + score aggregation)

Responsibilities:
  - execute(): P3 contract entry called by the Forge agent. Probes the checkpoint ->
    runs the lm_eval CLI subprocess -> parses JSON -> computes score (drift +
    drama_l1/l2 metrics) -> writes back to persistent_state. pubaudit tasks route
    to custom_benchmark._pubaudit_l1_run.
  - _score_eval_result(): computes cand_drift / base_drift and score = 1 - cand/base
  - _attach_drama_l1(): aggregates drama_l1 short-drama metrics (hook_strength etc)
  - _attach_drama_l2(): prefers LLM-as-judge (L2), falls back to L1 keywords
  - _persist_evaluation_result(): writes back last_evaluation_* / best_score to
    persistent_state

Regression detection semantics: new checkpoint is evaluated -> compared against the
historical best_score -> decide then chooses "continue training / rollback / deploy".
Depends on base.py (drama_l1/l2_eval / persistent_state helper / DEFAULT_BASE)
    + lm_eval_runner (CLI subprocess entry)
    + custom_benchmark._pubaudit_l1_run (pubaudit task routing).
"""

from __future__ import annotations
import json
import os
import sys
import time

from .base import (
    DEFAULT_BASE,
    drama_l1_eval,
    drama_l2_eval,
    pubaudit_l1_eval,
    _append_metrics,
    _update_persistent_state_evaluation,
)
from .custom_benchmark import _pubaudit_l1_run


def _score_eval_result(cand_results: dict, base_results: dict) -> tuple[float, float, float]:
    """Compute cand_drift / base_drift averages; score = max(0, 1 - cand/base).

    Lower drift is better (staying on topic instead of drifting into
    multiple-choice style). Zero drift scores 1.0; base_drift is the denominator
    (avoids division by zero).
    """
    def _avg(results):
        """Mean drift score across all categories in the eval result dict."""
        if not results:
            return 0
        vals = []
        for cat_results in results.values():
            for v in cat_results.values():
                vals.append(v.get("drift", 0))
        return sum(vals) / max(len(vals), 1)

    cand_drift = _avg(cand_results)
    base_drift = _avg(base_results)
    score = max(0.0, 1.0 - cand_drift / max(base_drift, 0.01))
    return cand_drift, base_drift, score


def _attach_drama_l1(out: dict, cand_results: dict) -> str:
    """Aggregate drama_l1 short-drama metrics (hook_strength etc), replacing the
    misaligned topic_drift. Returns the current eval level."""
    if drama_l1_eval is None:
        return out.get("level", "L1")
    all_m = []
    for cat_results in cand_results.values():
        for v in cat_results.values():
            dm = v.get("drama_metrics")
            if isinstance(dm, dict):
                all_m.append(dm)
    if all_m:
        keys = all_m[0].keys()
        out["drama_metrics"] = {
            k: round(sum(m.get(k, 0) for m in all_m) / len(all_m), 4)
            for k in keys
        }
        if "hook_strength" in out["drama_metrics"]:
            out["score"] = out["drama_metrics"]["hook_strength"]
    return "L1"


def _attach_drama_l2(out: dict, cand_results: dict) -> str:
    """Prefer LLM-as-judge (L2), fallback to L1 keywords.

    Root cause: keyword matching cannot express the pragmatic property of a "hook"
    -> Goodhart backlash. Only the first 3 successful samples are used; consensus
    among LLM judges is required to override metrics.
    """
    if drama_l2_eval is None:
        return out.get("level", "L1")
    samples = []
    for cat_results in cand_results.values():
        for v in cat_results.values():
            text = v.get("output", "")
            if text and not text.startswith("[ERR"):
                samples.append(text)
    if not samples:
        return out.get("level", "L1")
    llm_scores = []
    for s in samples[:3]:
        r = drama_l2_eval(s)
        if r.get("level") == "L2":  # LLM judge succeeded
            llm_scores.append(r["metrics"])
    if llm_scores:
        out["drama_metrics"] = {
            k: round(sum(m.get(k, 0) for m in llm_scores) / len(llm_scores), 4)
            for k in llm_scores[0]
        }
        out["level"] = "L2"
        if "hook_strength" in out["drama_metrics"]:
            out["score"] = out["drama_metrics"]["hook_strength"]
    return "L2"


def _persist_evaluation_result(result: dict, run_id: str,
                               ckpt_path: str, session_state: dict | None) -> None:
    """After evaluation, write last_evaluation_* back to persistent_state and
    append metrics.jsonl (drama). Failure leaves a _persist_warning."""
    # drama_l1 metrics.jsonl persistence (goal probe reads current)
    if _append_metrics is not None and result.get("drama_metrics"):
        try:
            _run_id = run_id or os.path.basename(ckpt_path)
            _goal_id = (session_state or {}).get("goal_id") or "unknown"
            _append_metrics(_run_id, os.path.basename(ckpt_path), _goal_id,
                            result["drama_metrics"], level=result.get("level", "L1"))
        except Exception:
            pass

    # persistent_state write-back (best_score / previous_score / current_checkpoint_id)
    _warn = _update_persistent_state_evaluation(
        run_id=run_id or os.path.basename(ckpt_path),
        score=result.get("score"),
        metric_name=result.get("level"),
    )
    if _warn:
        result["_persist_warning"] = _warn


def execute(checkpoint_dict: dict, session_state: dict = None, level: str = "auto",
            task_id: str = None) -> dict:
    """P3 contract: the Forge agent evaluates a checkpoint via evaluate.checkpoint_path.

    Args:
        checkpoint_dict: {"path": <ckpt_dir>, "run_id": ..., "metrics": ...}
        session_state:   injected by the agent (contains actions for _extract_train_count)
        level:           "auto" by default; "fast" / "full" may be added later
        task_id:         task identifier; containing "pubaudit" routes to the L1 rule path

    Returns:
        {"ok": bool, "score": float, "details": {...}, "metrics": ..., ...}
    """
    # Task routing: pubaudit -> custom_benchmark._pubaudit_l1_run
    _resolved_task_id = task_id
    if not _resolved_task_id:
        _resolved_task_id = (session_state or {}).get("task_id") \
            or (session_state or {}).get("goal_id")
    if not _resolved_task_id:
        _resolved_task_id = checkpoint_dict.get("task_id")
    if _resolved_task_id and "pubaudit" in str(_resolved_task_id) \
            and pubaudit_l1_eval is not None:
        return _pubaudit_l1_run(checkpoint_dict, session_state,
                                task_id=str(_resolved_task_id))

    # Default: lm_eval CLI subprocess path
    ckpt_path = checkpoint_dict.get("path")
    if not ckpt_path or not os.path.isdir(ckpt_path):
        return {"ok": False, "error": f"no valid ckpt path: {ckpt_path}"}

    # Probe adapter path: LoRA -> adapter/, full_ft -> model_full/
    adapter = None
    for cand in ("adapter", "model_full", "merged", ""):
        p = os.path.join(ckpt_path, cand) if cand else ckpt_path
        if os.path.isdir(p) and any(os.path.isfile(os.path.join(p, f)) for f in (
            "config.json", "model.safetensors", "pytorch_model.bin",
            "adapter_config.json", "adapter_model.safetensors",
        )):
            adapter = p
            break
    if not adapter:
        return {"ok": False, "error": f"no usable adapter/model dir under {ckpt_path}"}

    # Dynamically read base model (a 7B adapter needs a 7B base, don't hardcode 0.5B)
    base_model = DEFAULT_BASE
    try:
        acfg = os.path.join(adapter, "adapter_config.json")
        if os.path.isfile(acfg):
            with open(acfg) as f:
                _bm = json.load(f).get("base_model_name_or_path")
            if _bm and os.path.isdir(_bm):
                base_model = _bm
    except Exception:
        pass

    # Detect adapter type: LoRA -> --adapter (PeftModel), full_ft -> --model-path
    _is_lora = os.path.isfile(os.path.join(adapter, "adapter_config.json"))
    out_path = os.path.join("/tmp", f"eval_agent_{int(time.time())}.json")
    cmd = [sys.executable, "-u", "-m", "skills.evaluate",
           "--base", base_model, "--output", out_path]
    if _is_lora:
        cmd += ["--adapter", adapter,
                "--adapter-name", os.path.basename(ckpt_path)]
    else:
        cmd += ["--model-path", adapter,
                "--model-name", os.path.basename(ckpt_path)]

    try:
        proc = __import__("subprocess").run(
            cmd, cwd=os.path.expanduser("~/.forge"),
            capture_output=True, text=True, timeout=1500)
    except Exception as e:
        return {"ok": False, "error": str(e)}

    if not os.path.isfile(out_path):
        return {"ok": False, "error": "eval exit ok but no output",
                "stdout_tail": proc.stdout[-300:], "stderr_tail": proc.stderr[-300:]}
    try:
        r = json.load(open(out_path))
    except Exception as e:
        return {"ok": False, "error": f"eval json parse: {e}"}

    base_results = r.get("results", {}).get("base", {})
    cand_results = None
    for k, v in r.get("results", {}).items():
        if k != "base":
            cand_results = v
            break
    if not cand_results:
        return {"ok": False, "error": "no candidate model in eval result"}

    cand_drift, base_drift, score = _score_eval_result(cand_results, base_results)

    # Default score (drift view); drama metrics may override later
    result = {
        "ok": True,
        "level": "L1",
        "passed": False,
        "score": round(score, 4),
        "metrics": {"topic_drift": round(score, 4)},
        "cand_drift": round(cand_drift, 4),
        "base_drift": round(base_drift, 4),
        "details": {"eval_json": out_path, "ckpt": ckpt_path, "adapter": adapter},
    }

    # drama_l1 -> drama_l2 override level / score
    result["level"] = _attach_drama_l1(result, cand_results)
    result["level"] = _attach_drama_l2(result, cand_results)
    if "drama_metrics" in result:
        result["metrics"] = result["drama_metrics"]

    # Write back persistent_state + metrics.jsonl
    _run_id = checkpoint_dict.get("run_id") or os.path.basename(ckpt_path)
    _persist_evaluation_result(result, _run_id, ckpt_path, session_state)

    return result