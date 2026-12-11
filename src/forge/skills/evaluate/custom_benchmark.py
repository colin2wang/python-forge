"""evaluate.custom_benchmark — Forge-specific publication-audit (pubaudit) evaluation pipeline

Responsibilities: _extract_pubaudit_json (5-layer tolerant parsing + key
normalization) / _pubaudit_l1_run / _log_pubaudit_mlflow.
Depends on: base.py (key normalization / metrics) + lm_eval_runner.py (loading / inference).
"""

from __future__ import annotations
import json
import os
import re
import sys

import torch

from forge.skills.experience_store import record_evaluation_experience

from .base import (
    pubaudit_l1_eval,
    _normalize_pubaudit_keys,
    _update_persistent_state_evaluation,
)
from .lm_eval_runner import load_with_adapter, load_full_model, gen


def _extract_pubaudit_json(text: str):
    """Extract JSON from model output, tolerant version (5-layer parsing strategy
    + key normalization + issues[] fallback)."""
    s = (text or "").strip()
    if not s:
        return None

    # --- Strategy 1: strip ```json ... ``` fence ---
    if s.startswith("```"):
        try:
            s = s.split("\n", 1)[1].rsplit("```", 1)[0]
        except Exception:
            pass

    # --- Strategy 2: clean common JSON errors (full-width commas / comments / trailing commas / single quotes) ---
    def _clean_json(candidate: str) -> str:
        """Normalize common LLM JSON typos (full-width punctuation, comments, trailing commas)."""
        c = candidate
        c = c.replace("，", ",").replace("；", ";")
        c = re.sub(r"//[^\n]*", "", c)
        c = re.sub(r"/\*.*?\*/", "", c, flags=re.DOTALL)
        c = re.sub(r",(\s*[}\]])", r"\1", c)
        return c.strip()

    def _try_parse(candidate: str):
        """Try parsing raw then cleaned JSON; return the object or None."""
        cleaned = _clean_json(candidate)
        for trial in (candidate, cleaned):
            try:
                return json.loads(trial)
            except Exception:
                continue
        return None

    # --- Strategy 3: parse the whole string ---
    obj = _try_parse(s)
    if obj is None:
        # --- Strategy 4: slice from first { to last } ---
        i, j = s.find("{"), s.rfind("}")
        if i >= 0 and j > i:
            obj = _try_parse(s[i:j + 1])
    if obj is None:
        # --- Strategy 5: balanced-brace scan, find the first parseable object ---
        start = s.find("{")
        while start != -1 and obj is None:
            depth = 0
            for end in range(start, len(s)):
                ch = s[end]
                if ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        obj = _try_parse(s[start:end + 1])
                        break
            start = s.find("{", start + 1)

    if obj is None:
        return None

    # === Key normalization ===
    obj = _normalize_pubaudit_keys(obj)

    # === Top-level field fallback (hoisted from issues[]) ===
    if isinstance(obj, dict):
        issues = obj.get("issues")
        if isinstance(issues, list) and issues:
            first = next((it for it in issues if isinstance(it, dict)), {})
            for fld in ("risk_tag", "legal_regulation", "recommendation",
                        "confidence", "evidence_quote"):
                if fld not in obj and fld in first:
                    obj[fld] = first[fld]
            if "evidence_quote" not in obj and isinstance(first.get("analysis_notes"), str):
                obj["evidence_quote"] = first["analysis_notes"]

    return obj


def _resolve_pubaudit_model_and_samples(
    checkpoint_dict: dict,
    session_state: dict | None,
    task_id: str,
):
    """Resolve the ckpt path -> detect adapter (full_ft / LoRA) -> load samples.
    Returns a tuple or an error dict."""
    ckpt_path = checkpoint_dict.get("path")
    if not ckpt_path or not os.path.isdir(ckpt_path):
        return ({"ok": False, "level": "L1",
                 "error": f"no valid ckpt path: {ckpt_path}",
                 "task_id": task_id},)

    adapter = None
    adapter_kind = "full"
    # Detect full_ft first
    for cand in ("model_full", "merged"):
        p = os.path.join(ckpt_path, cand)
        if os.path.isdir(p) and any(
            os.path.isfile(os.path.join(p, f))
            for f in ("config.json", "model.safetensors", "pytorch_model.bin")
        ):
            adapter = p
            break
    # Then detect LoRA
    if adapter is None:
        for cand in ("adapter", ""):
            p = os.path.join(ckpt_path, cand) if cand else ckpt_path
            if os.path.isdir(p) and any(
                os.path.isfile(os.path.join(p, f))
                for f in ("adapter_config.json", "adapter_model.safetensors")
            ):
                adapter = p
                adapter_kind = "lora"
                break
    if adapter is None:
        # Fallback: ckpt_path itself has adapter_config.json -> treat as lora
        if os.path.isfile(os.path.join(ckpt_path, "adapter_config.json")):
            adapter = ckpt_path
            adapter_kind = "lora"
        else:
            adapter = ckpt_path  # true degrade: treat ckpt_path as the full model directory

    # Load samples
    samples = []
    if session_state and isinstance(session_state.get("eval_samples"), list):
        samples = session_state["eval_samples"]
    else:
        default_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "data", "pubaudit_eval.jsonl",
        )
        if os.path.isfile(default_path):
            try:
                with open(default_path, encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if line:
                            samples.append(json.loads(line))
            except Exception:
                pass

    # Early exit: with no samples don't load a 14GB model (regression fix —
    # this check had been moved to after model loading during the refactor)
    if not samples:
        return ({"ok": False, "level": "L1",
                 "error": "no eval samples (need session_state.eval_samples or "
                          "data/pubaudit_eval.jsonl)",
                 "task_id": task_id},)

    # Load model
    if adapter_kind == "lora":
        _acfg = os.path.join(adapter, "adapter_config.json")
        _base = None
        try:
            with open(_acfg, encoding="utf-8") as _f:
                _base = json.load(_f).get("base_model_name_or_path")
        except Exception:
            _base = None
        if not _base or not os.path.isdir(_base):
            return ({"ok": False, "level": "L1",
                     "error": f"lora adapter missing valid base_model_name_or_path: {adapter}",
                     "task_id": task_id},)
        tok, model = load_with_adapter(_base, adapter)
    else:
        tok, model = load_full_model(adapter)

    return (tok, model, samples, ckpt_path, adapter, adapter_kind)


def _run_pubaudit_inference(model, tok, samples) -> tuple[list, list]:
    """Per-sample inference + L1 evaluation (eval-side temperature 0.3, no NEFTune)."""
    overall_scores = []
    per_sample = []
    for i, sample in enumerate(samples):
        prompt = sample.get("prompt", "") or sample.get("page_text", "")
        page_text = sample.get("page_text") or prompt.split("\n\n", 1)[-1]
        golden_tags = sample.get("golden_tags") or []
        if not golden_tags and isinstance(sample.get("_meta"), dict):
            tag = sample["_meta"].get("tag")
            if tag:
                golden_tags = [tag]
        try:
            txt = gen(model, tok, prompt, max_new=4096,
                      temperature=0.3, top_p=0.95)
            pred = _extract_pubaudit_json(txt)
            if pred is None:
                per_sample.append({"i": i, "ok": False, "raw": txt[:200],
                                   "error": "no_json"})
                continue
            scores = pubaudit_l1_eval(pred, page_text=page_text,
                                      golden_tags=golden_tags)
            overall_scores.append(scores["overall"])
            per_sample.append({
                "i": i,
                "ok": True,
                "overall": scores["overall"],
                "parts": scores,
                "pred": pred,
                "tag": sample.get("_meta", {}).get("tag"),
                "difficulty": sample.get("_meta", {}).get("difficulty", "L0_explicit"),
            })
        except Exception as _e:
            per_sample.append({"i": i, "ok": False, "error": str(_e)})
    del model
    torch.cuda.empty_cache()
    return overall_scores, per_sample


def _attach_multi_judge(out: dict, per_sample: list) -> None:
    """4-judge multi_judge (chain_of_thought_quality_multi). Takes the CoT of the
    first 3 ok samples, runs the first 4 JUDGES, normalizes 1-10 -> 0-1;
    consensus rate >= 0.6 counts as "recognized"."""
    try:
        sys.path.insert(0, "/home/bwang")
        sys.path.insert(0, "/home/bwang/.forge")
        from forge.skills.metrics.multi_judge import _judge_scores, JUDGES
        per_judge_summary = {}
        for s in [x for x in per_sample
                  if x.get("ok") and isinstance(x.get("pred"), dict)][:3]:
            cot = s["pred"].get("chain_of_thought")
            if isinstance(cot, dict):
                txt_pred = "\n".join(str(v) for v in cot.values() if v is not None)
            elif isinstance(cot, list):
                txt_pred = "\n".join(str(v) for v in cot if v is not None)
            else:
                txt_pred = str(cot or "")
            if not txt_pred:
                continue
            for name in list(JUDGES.keys())[:4]:
                try:
                    r = _judge_scores(name, JUDGES[name], txt_pred,
                                      ["cot_quality"])
                    s_val = None
                    if isinstance(r, dict) and isinstance(r.get("scores"), dict):
                        raw_v = r["scores"].get("cot_quality")
                        if isinstance(raw_v, (int, float)):
                            s_val = float(raw_v)
                        elif isinstance(raw_v, str):
                            try:
                                s_val = float(raw_v)
                            except ValueError:
                                s_val = None
                    if s_val is not None:
                        per_judge_summary.setdefault(name, []).append(s_val)
                except Exception:
                    pass
        # Normalize 1-10 -> 0-1
        per_judge_norm = {}
        for name, sl in per_judge_summary.items():
            if sl:
                norm = max(0.0, min(1.0, (sum(sl) / len(sl) - 1.0) / 9.0))
                per_judge_norm[name] = norm
                out.setdefault("per_judge_cot_quality", {})[name] = round(norm, 3)
        responded = [n for n in per_judge_norm]
        if len(responded) >= 2:
            agreed = sum(1 for n in responded if per_judge_norm[n] >= 0.6)
            consensus = agreed / len(responded)
            out["chain_of_thought_quality_multi"] = round(consensus, 4)
            out["cot_consensus_count"] = agreed
            out["cot_judges_responded"] = len(responded)
        else:
            out["cot_multi_insufficient"] = (
                f"{len(responded)} judge(s) responded (<2), skip multi score")
    except Exception as _je:
        out["cot_multi_err"] = str(_je)[:200]


def _summarize_pubaudit_metrics(out: dict, per_sample: list,
                                task_id: str, run_id: str) -> None:
    """Aggregate metrics (parse_ok/recall/hidden_intent_detection) + write
    experience_store / metrics.jsonl.

    The primary metric is assigned by the caller: multi_judge consensus rate
    first, falling back to pubaudit_l1_overall.
    """
    parsed_samples = [s for s in per_sample if s.get("ok")]
    recalls = [
        float((s.get("parts") or {}).get("risk_tag_recall", 0.0))
        for s in parsed_samples
    ]
    out["metrics"].update({
        "parse_ok": len(parsed_samples) / len(per_sample) if per_sample else 0.0,
        "tag_match": sum(v >= 1.0 for v in recalls) / len(parsed_samples)
                     if parsed_samples else 0.0,
        "recall": sum(recalls) / len(recalls) if recalls else 0.0,
    })

    # hidden_intent_detection: mean risk_tag_recall over L2 (academic-disguise)
    # and L3 (archaic-allusion) samples (goal contract: hidden-intent L2-L3
    # detection rate >= 0.70)
    hidden_recalls = [
        float((s.get("parts") or {}).get("risk_tag_recall", 0.0))
        for s in parsed_samples
        if (s.get("difficulty") or "") in ("L2_academic", "L3_archaic")
    ]
    out["metrics"]["hidden_intent_detection"] = (
        round(sum(hidden_recalls) / len(hidden_recalls), 4)
        if hidden_recalls else 0.0
    )
    out["metrics"]["hidden_intent_n"] = len(hidden_recalls)

    # Aggregate predicted_tags (for experience_store)
    predicted_tags = []
    for sample in parsed_samples:
        prediction = sample.get("pred") if isinstance(sample.get("pred"), dict) else {}
        issues = prediction.get("issues") if isinstance(prediction.get("issues"),
                                                        list) else []
        predicted_tags.extend(
            issue.get("risk_tag") for issue in issues if isinstance(issue, dict)
        )

    # Write experience_store (Forge memory)
    try:
        out["experience_record"] = record_evaluation_experience(
            task=task_id,
            data_hash=None,
            recall=out["metrics"]["recall"],
            parse_ok=out["metrics"]["parse_ok"],
            tag_match=out["metrics"]["tag_match"],
            predicted_tags=predicted_tags,
            source_run_id=run_id,
        )
    except Exception as experience_error:
        out["experience_record"] = {
            "written": False,
            "error": f"{type(experience_error).__name__}: {experience_error}",
        }

    # Write metrics.jsonl — 4-level fallback chain ensures the metrics dict is
    # never empty, fixing the "pubaudit_l1_overall: null" bug that persisted for
    # 2 days. Priority: chain_of_thought_quality_multi > pubaudit_l1_overall >
    # score > any non-None metrics value.
    _metric_name = (
        "chain_of_thought_quality_multi" if out.get("chain_of_thought_quality_multi") is not None
        else "pubaudit_l1_overall" if out.get("pubaudit_l1_overall") is not None
        else "score" if out.get("score") is not None
        else None
    )
    if _metric_name is None:
        # Last fallback: find the first non-None value in out["metrics"]
        _fallback_metrics = out.get("metrics") or {}
        for _k, _v in _fallback_metrics.items():
            if _v is not None:
                _metric_name = _k
                break
    if _metric_name is None:
        # Truly no data — use 0 and mark the fallback, don't let
        # metrics_record["metrics"] be {None: None}
        _metric_name = "fallback_zero"
        _metric_value = 0.0
    else:
        _metric_value = out.get(_metric_name)
    metrics_record = {
        "run_id": run_id,
        "checkpoint_id": run_id,
        "goal_id": task_id,
        "level": "L2",
        "metrics": {_metric_name: _metric_value},
        "score": out.get("score"),
        "evaluator_version": "multi-v2",
        # Keep the full raw metrics set (so chain_of_thought_quality_multi=None
        # is visible when debugging)
        "_all_metrics": {k: v for k, v in (out.get("metrics") or {}).items()},
    }
    metrics_path = os.path.expanduser("~/.forge/metrics.jsonl")
    os.makedirs(os.path.dirname(metrics_path), exist_ok=True)
    try:
        with open(metrics_path, "a", encoding="utf-8") as metrics_file:
            metrics_file.write(json.dumps(metrics_record, ensure_ascii=False) + "\n")
    except Exception as _me:
        out["_metrics_write_warning"] = f"metrics.jsonl write failed: {_me}"


def _log_pubaudit_mlflow(checkpoint_dict: dict, per_sample: list) -> str | None:
    """Log pubaudit L1 key metrics to MLflow + manifest.json."""
    if not per_sample:
        return None
    checkpoint = checkpoint_dict.get("path") or ""
    run_id = (checkpoint_dict.get("metrics") or {}).get("mlflow_run_id")
    run_dir = checkpoint
    if os.path.basename(str(run_dir)) in {"adapter", "model_full", "merged"}:
        run_dir = os.path.dirname(os.path.abspath(run_dir))
    run_id_file = os.path.join(run_dir, "mlflow_run_id.txt")
    if not run_id and os.path.isfile(run_id_file):
        with open(run_id_file, encoding="utf-8") as metric_file:
            run_id = metric_file.read().strip() or None
    if not run_id:
        return None

    parsed_samples = [s for s in per_sample if s.get("ok")]
    recalls = [
        float((s.get("parts") or {}).get("risk_tag_recall", 0.0))
        for s in parsed_samples
    ]
    metrics = {
        "parse_ok": len(parsed_samples) / len(per_sample),
        "parse_ok_count": len(parsed_samples),
        "tag_match": sum(v >= 1.0 for v in recalls) / len(parsed_samples)
                     if parsed_samples else 0.0,
        "tag_match_count": sum(v >= 1.0 for v in recalls),
        "recall": sum(recalls) / len(recalls) if recalls else 0.0,
        "risk_tag_recall": sum(recalls) / len(recalls) if recalls else 0.0,
        "eval_total": len(per_sample),
    }
    try:
        import mlflow
        from mlflow.tracking import MlflowClient
        tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
        mlflow.set_tracking_uri(tracking_uri)
        client = MlflowClient(tracking_uri=tracking_uri)
        for name, value in metrics.items():
            if isinstance(value, (int, float)):
                client.log_metric(run_id, name, float(value))
        client.set_tag(run_id, "pubaudit_eval", "completed")
        client.set_tag(run_id, "eval_checkpoint", os.path.abspath(checkpoint))
        # Artifact persistence — log a manifest.json
        try:
            from forge.skills.mlflow_artifact_log import log_mlflow_manifest
            import mlflow as _mlf
            _manifest_dir = client.get_run(run_id).info.artifact_uri
            with _mlf.start_run(run_id=run_id):
                log_mlflow_manifest(
                    tag="eval_complete",
                    base_model=None,
                    extra={
                        "checkpoint": os.path.abspath(checkpoint),
                        "metrics": {k: v for k, v in metrics.items()
                                    if isinstance(v, (int, float))},
                    },
                )
        except Exception:
            pass
    except Exception:
        return None
    return run_id


def _pubaudit_l1_run(checkpoint_dict: dict, session_state: dict = None,
                     task_id: str = "pubaudit") -> dict:
    """Publication-audit SLM evaluation: load model -> infer (T=0.3) -> L1 rule
    scoring -> multi_judge -> persist.

    Sample source priority: session_state.eval_samples > data/pubaudit_eval.jsonl.
    """
    # Resolve model + samples
    _resolved = _resolve_pubaudit_model_and_samples(checkpoint_dict, session_state,
                                                   task_id)
    if isinstance(_resolved[0], dict) and _resolved[0].get("ok") is False:
        return _resolved[0]
    tok, model, samples, ckpt_path, adapter, adapter_kind = _resolved
    if not samples:
        return {
            "ok": False,
            "level": "L1",
            "error": "no eval samples (need session_state.eval_samples or "
                     "data/pubaudit_eval.jsonl)",
            "task_id": task_id,
        }

    # Inference + L1 evaluation
    overall_scores, per_sample = _run_pubaudit_inference(model, tok, samples)

    final = (sum(overall_scores) / len(overall_scores)) if overall_scores else 0.0
    out = {
        "ok": True,
        "level": "L1",
        "passed": False,
        "score": round(final, 4),
        "metrics": {
            "pubaudit_l1_overall": round(final, 4),
            "n_samples": len(samples),
            "n_scored": len(overall_scores),
        },
        "details": {"task_id": task_id, "ckpt": ckpt_path, "adapter": adapter,
                    "per_sample": per_sample},
    }

    # 4-judge multi_judge
    _attach_multi_judge(out, per_sample)

    # Aggregate metrics + write metrics.jsonl / experience_store
    run_id = checkpoint_dict.get("run_id") or os.path.basename(
        os.path.normpath(ckpt_path or ""))
    _summarize_pubaudit_metrics(out, per_sample, task_id, run_id)

    # Primary metric: multi_judge consensus rate feeds score first (goal.primary_metric)
    if out.get("chain_of_thought_quality_multi") is not None:
        out["score"] = out["chain_of_thought_quality_multi"]
        out["passed"] = out["score"] >= 0.66
        out["primary_metric"] = "chain_of_thought_quality_multi"
    else:
        out["primary_metric"] = "pubaudit_l1_overall"

    # MLflow persistence
    mlflow_run_id = _log_pubaudit_mlflow(checkpoint_dict, per_sample)
    if mlflow_run_id:
        out["mlflow_run_id"] = mlflow_run_id

    # After successful evaluation, write last_evaluation_* back to persistent_state
    _warn = _update_persistent_state_evaluation(run_id, out.get("score"),
                                                metric_name=out.get("primary_metric"))
    if _warn:
        out["_persist_warning"] = _warn

    return out