"""
think/diagnose.py — diagnosis engine

Dual path: LLM diagnosis + degrade() rule engine.
When LLM is unreachable, degrade() takes over automatically.
All I/O paths use try/except; must not crash the loop.

Input contract (session):
  - session.get("status") -> Dict[str, Any]  # Sense 6-probe snapshot (gpu/data/model/training/external/goal)
  - or object session.status

Output contract:
  {
    "overall_status": "ok|warning|critical|unknown",
    "diagnosis_source": "llm|degrade|error",
    "diagnosis_summary": str,
    "findings": [{"area": str, "severity": str, "summary": str}, ...],
    "escalate": bool,
    "suggested_action": "wait|train|escalate|retrain|rollback|restart_service|none|evaluate"
  }
"""

import os
from typing import Any, Dict, List, Optional, Union

# ── Constants ──────────────────────────────────────────────────────────────
VALID_ACTIONS = {"wait", "train", "escalate", "retrain", "rollback", "restart_service", "none", "evaluate"}
VALID_STATUS = {"ok", "warning", "critical", "unknown"}
LLM_TIMEOUT_S = 15.0
OLLAMA_URL = "http://localhost:11434/api/generate"
# Fallback chain: local Ollama first; other endpoints can be added here
DEFAULT_LLM_MODELS = ("qwen2.5:7b", "qwen2:7b", "llama3:8b")


# ── Utility functions ──────────────────────────────────────────────────────────

def _get_status(session: Any) -> Dict[str, Any]:
    """Compatible with two session shapes: ADK-style .get() or bare .status attribute.

    Inconsistent session shape must not crash diagnosis.
    """
    try:
        if session is None:
            return {}
        # ADK-style: session.get("status", {})
        getter = getattr(session, "get", None)
        if callable(getter):
            try:
                val = getter("status")
                if isinstance(val, dict):
                    return val
            except Exception:
                pass
        # Bare object: session.status
        val = getattr(session, "status", None)
        if isinstance(val, dict):
            return val
        # Already a dict
        if isinstance(session, dict):
            return session
        return {}
    except Exception:
        return {}


def _coerce_action(action: Any) -> str:
    """Normalize LLM output to VALID_ACTIONS; unknown values fall back to 'wait' (safest)."""
    try:
        s = str(action).strip().lower()
    except Exception:
        return "wait"
    if s in VALID_ACTIONS:
        return s
    # Alias mapping (LLM often writes these wrong)
    aliases = {
        "none": "none",
        "do_nothing": "none",
        "stop": "wait",
        "hold": "wait",
        "sleep": "wait",
        "fine_tune": "train",
        "training": "train",
        "retry": "retrain",
        "redo": "retrain",
        "human": "escalate",
        "alert": "escalate",
        "revert": "rollback",
        "restart": "restart_service",
        # Key aliases: should evaluate after training instead of infinite train
        "eval": "evaluate",
        "evaluation": "evaluate",
        "evaluate_checkpoint": "evaluate",
        "assess": "evaluate",
        "score": "evaluate",
    }
    return aliases.get(s, "wait")


def _detect_data_drift() -> Dict[str, Any]:
    """Detect whether "current training data vs latest ckpt data" has changed.

    Returns:
        {
          "data_updated": bool,        # True iff current data hash != ckpt dataset_hash
          "current_hash": str|None,    # sha256(hex) of current training data, None means detection failed
          "ckpt_hash": str|None,       # dataset_hash from ckpt metrics.json, None means no ckpt or no hash
          "data_path": str|None,       # current training data path (prefers FORGE_TRAINING_DATA env, fallback latest cleaned)
          "reason": str,
        }

    Data path resolution priority (matches _train_subprocess.py payload.training_data_path):
      1. FORGE_TRAINING_DATA env
      2. latest mtime *.jsonl under ~/.forge/data/training/cleaned/

    Purpose: LLM/degrade may mistake "old-data-trained ckpt" for valid ckpt and prefer evaluate,
    wasting compute. The truth is: data has been updated -> old ckpt will inevitably overfit/
    distribution-shift -> should retrain, not evaluate.
    """
    try:
        import glob as _glob
        import hashlib as _hashlib

        # 1) Resolve current data path
        _data_path = os.environ.get("FORGE_TRAINING_DATA")
        if not _data_path or not os.path.isfile(_data_path):
            _cleaned_dir = os.path.expanduser("~/.forge/data/training/cleaned")
            if os.path.isdir(_cleaned_dir):
                _cands = sorted(
                    _glob.glob(os.path.join(_cleaned_dir, "*.jsonl")),
                    key=os.path.getmtime,
                    reverse=True,
                )
                if _cands:
                    _data_path = _cands[0]
        if not _data_path or not os.path.isfile(_data_path):
            return {
                "data_updated": False, "current_hash": None, "ckpt_hash": None,
                "data_path": _data_path, "reason": "no_training_data",
            }

        # 2) Compute current data hash (sha256)
        _h = _hashlib.sha256()
        with open(_data_path, "rb") as _f:
            for _chunk in iter(lambda: _f.read(8192), b""):
                _h.update(_chunk)
        _cur_hash = _h.hexdigest()

        # 3) Read ckpt metrics.json dataset_hash (latest ckpt, not just any ckpt)
        _ckpt_hash = None
        try:
            from forge.skills.checkpoint_tracker import (
                resolve_latest_checkpoint, DEFAULT_CHECKPOINT_BASE,
            )
            _latest_name = resolve_latest_checkpoint(DEFAULT_CHECKPOINT_BASE)
            if _latest_name:
                _metrics_path = os.path.join(
                    DEFAULT_CHECKPOINT_BASE, _latest_name, "metrics.json"
                )
                if os.path.isfile(_metrics_path):
                    import json as _json
                    with open(_metrics_path, "r", encoding="utf-8") as _mf:
                        _m = _json.load(_mf)
                    _ckpt_hash = _m.get("dataset_hash")
        except Exception:
            _ckpt_hash = None

        # 4) Compare
        _data_updated = bool(
            _ckpt_hash and _cur_hash and _cur_hash != _ckpt_hash
        )
        return {
            "data_updated": _data_updated,
            "current_hash": _cur_hash,
            "ckpt_hash": _ckpt_hash,
            "data_path": _data_path,
            "reason": (
                f"data_updated: {_cur_hash[:8] if _cur_hash else '?'} != "
                f"ckpt {_ckpt_hash[:8] if _ckpt_hash else '?'}"
                if _data_updated else "data_in_sync"
            ),
        }
    except Exception as _e:
        return {
            "data_updated": False, "current_hash": None, "ckpt_hash": None,
            "data_path": None, "reason": f"detect_crashed: {type(_e).__name__}: {_e}",
        }


def _check_unevaluated_ckpt() -> Dict[str, Any]:
    """Detect "training completed but evaluation not done" state.

    Returns:
        {
          "has_ckpt": bool,       # checkpoints/latest symlink points to valid adapter checkpoint
          "ckpt_name": str|None,  # checkpoint directory basename
          "ckpt_mtime": float,    # checkpoint directory mtime (epoch s)
          "last_eval_ts": float,  # last evaluation timestamp (from persistent_state.json, 0 means never evaluated)
          "should_evaluate": bool,
          "reason": str,
        }

    Conditions for should_evaluate=True (strongest to weakest, any one triggers):
      a) checkpoints/latest points to valid adapter, but best_score == 0.0 and training_history empty
         (typical scenario: training completed + evaluation chain never ran + training count not written back)
      b) checkpoints/latest points to valid adapter, and ckpt_mtime > last_eval_ts
         (new version trained, this version not yet evaluated)
    """
    try:
        from forge.skills.checkpoint_tracker import (
            resolve_latest_checkpoint, DEFAULT_CHECKPOINT_BASE,
        )
        import time as _t
        ckpt_base = DEFAULT_CHECKPOINT_BASE
        ckpt_name = None
        try:
            ckpt_name = resolve_latest_checkpoint(ckpt_base)
        except Exception:
            ckpt_name = None

        result = {
            "has_ckpt": bool(ckpt_name),
            "ckpt_name": ckpt_name,
            "ckpt_mtime": 0.0,
            "last_eval_ts": 0.0,
            "should_evaluate": False,
            "reason": "no_checkpoint",
            "data_updated": False,
        }

        # Data hash changed -> old ckpt obsolete, should not evaluate.
        # Old ckpt was "trained on old data", data has been updated -> evaluating obsolete ckpt is meaningless.
        # Set should_evaluate=False, degrade/downstream goes to train branch (let retrain run).
        # This is the key fix for "diagnose infinite loop evaluating obsolete ckpt".
        _drift = _detect_data_drift()
        result["data_updated"] = _drift.get("data_updated", False)
        if _drift.get("data_updated"):
            result["should_evaluate"] = False
            result["reason"] = (
                f"data_updated -> ckpt obsolete, retrain required "
                f"(current={_drift.get('current_hash', '?')[:8]} != "
                f"ckpt={_drift.get('ckpt_hash', '?')[:8]}, "
                f"data={_drift.get('data_path')})"
            )
            return result

        if not ckpt_name:
            return result

        ckpt_full = os.path.join(ckpt_base, ckpt_name)
        try:
            result["ckpt_mtime"] = os.path.getmtime(ckpt_full)
        except OSError:
            pass

        # Read persistent_state.json: last_evaluation_ts + best_score + training_history
        try:
            ps_path = os.path.expanduser("~/.forge/persistent_state.json")
            if os.path.isfile(ps_path):
                import json as _json
                with open(ps_path, "r", encoding="utf-8") as f:
                    ps = _json.load(f)
                result["last_eval_ts"] = float(ps.get("last_evaluation_ts") or 0.0)
                best_score = float(ps.get("best_score") or 0.0)
                training_history = ps.get("training_history") or []
            else:
                best_score = 0.0
                training_history = []
        except Exception:
            best_score = 0.0
            training_history = []

        # Condition (a): training completed + never evaluated (best_score=0 + history empty)
        if best_score == 0.0 and not training_history:
            result["should_evaluate"] = True
            result["reason"] = (
                f"checkpoint {ckpt_name} exists but no eval run "
                f"(best_score=0.0, training_history empty)"
            )
            return result

        # Condition (b): new ckpt mtime > last eval time
        if result["ckpt_mtime"] > 0 and result["ckpt_mtime"] > result["last_eval_ts"]:
            # Also confirm metrics.json exists in ckpt_dir (training actually ran, not just half-done)
            metrics_path = os.path.join(ckpt_full, "metrics.json")
            if os.path.isfile(metrics_path):
                result["should_evaluate"] = True
                result["reason"] = (
                    f"checkpoint {ckpt_name} newer than last eval "
                    f"(mtime={result['ckpt_mtime']:.0f} > last_eval_ts={result['last_eval_ts']:.0f})"
                )
                return result

        result["reason"] = "eval_up_to_date"
        return result
    except Exception as e:
        return {
            "has_ckpt": False,
            "ckpt_name": None,
            "ckpt_mtime": 0.0,
            "last_eval_ts": 0.0,
            "should_evaluate": False,
            "reason": f"check_crashed: {type(e).__name__}: {e}",
        }



def _apply_data_drift_override(diagnosis: Dict[str, Any]) -> Dict[str, Any]:
    """Force override suggested_action when data is updated.

    Background: LLM/heuristic may both judge evaluate based on best_score=0.0 + ckpt exists.
      But if data hash has changed (data_updated=True), old ckpt was "trained on old data",
      evaluating old ckpt is completely meaningless — should directly retrain.

    Key fix:
      LLM path bypasses _check_unevaluated_ckpt (it's only called inside degrade()).
      Here at the end of diagnose() (whether LLM or degrade finished), force an override layer,
      ensuring suggested_action is no longer stuck on LLM's evaluate preference.

    Args:
        diagnosis: existing diagnose return dict (contains suggested_action / diagnosis_source).

    Returns:
        New dict: if data_updated=True and suggested_action in {evaluate, wait, none},
                   override to retrain (and add finding explanation);
                   suggested_action in {train, retrain} skip (LLM already correct);
                   suggested_action in {escalate, rollback, restart_service} skip
                     (hard actions represent critical infrastructure issues, cannot be overridden by data_drift);
                   otherwise return as-is (avoid meaningless override).
    """
    try:
        ckpt_check = _check_unevaluated_ckpt()
        if not ckpt_check.get("data_updated"):
            return diagnosis

        cur_action = (diagnosis.get("suggested_action") or "wait").lower()
        # If already train/retrain, let it pass — LLM may also be correct (no forced override needed in this scenario)
        if cur_action in ("train", "retrain"):
            return diagnosis
        # Hard actions (escalate/rollback/restart_service) represent "critical infrastructure issues"
        # (GPU down / service dead / model rollback), must be handled with higher priority than "data updated".
        # Even if data_updated=True, cannot rewrite escalate to retrain —
        # that would make Forge try to train on a machine with GPU already down, directly crash.
        # Only override "soft actions" (evaluate/wait/none) -> retrain.
        _HARD_ACTIONS = {"escalate", "rollback", "restart_service"}
        if cur_action in _HARD_ACTIONS:
            return diagnosis

        # Force override: data updated + old ckpt obsolete + current is soft action -> retrain
        new_diag = dict(diagnosis)
        new_diag["suggested_action"] = "retrain"
        # Add finding (audit + debug observability)
        new_findings = list(diagnosis.get("findings") or [])
        new_findings.append({
            "area": "data_drift",
            "severity": "info",
            "summary": ckpt_check.get("reason", "data_updated -> ckpt obsolete"),
        })
        new_diag["findings"] = new_findings
        # Append override explanation to summary end (for log reading)
        old_summary = str(diagnosis.get("diagnosis_summary") or "")
        new_diag["diagnosis_summary"] = (
            f"{old_summary} [data_drift override: ckpt obsolete, retrain]".strip()
        )
        # Add _data_drift_override flag (downstream observability)
        new_diag["_data_drift_override"] = True
        new_diag["_data_drift_original_action"] = cur_action
        return new_diag
    except Exception:
        return diagnosis


def _coerce_status(s: Any) -> str:
    """Normalize status string to VALID_STATUS; unknown falls back to 'unknown'."""
    try:
        v = str(s).strip().lower()
    except Exception:
        return "unknown"
    return v if v in VALID_STATUS else "unknown"


def _coerce_findings(raw: Any) -> List[Dict[str, str]]:
    """Tolerant parsing of LLM findings field: may be list[dict] / list[str] / string / None.

    Normalizes to [{"area": str, "severity": str, "summary": str}, ...].
    """
    out: List[Dict[str, str]] = []
    if raw is None:
        return out
    if isinstance(raw, str):
        out.append({"area": "general", "severity": "info", "summary": raw})
        return out
    if isinstance(raw, dict):
        out.append({
            "area": str(raw.get("area", "general")),
            "severity": str(raw.get("severity", "info")),
            "summary": str(raw.get("summary", raw.get("message", ""))),
        })
        return out
    if isinstance(raw, list):
        for item in raw:
            if isinstance(item, dict):
                out.append({
                    "area": str(item.get("area", "general")),
                    "severity": str(item.get("severity", "info")),
                    "summary": str(item.get("summary", item.get("message", ""))),
                })
            elif isinstance(item, str) and item.strip():
                out.append({"area": "general", "severity": "info", "summary": item.strip()})
    return out


def _extract_json(text: str) -> Optional[str]:
    """Extract the first complete JSON object from LLM free text.

    Tolerant: ```json ... ``` fences, brace matching, best-effort on truncated content.
    """
    try:
        if not text:
            return None
        s = text.strip()
        # Strip markdown code fence
        if "```" in s:
            try:
                # Take content between first ``` and next ```
                parts = s.split("```")
                for p in parts:
                    p2 = p.strip()
                    if p2.startswith("json"):
                        p2 = p2[4:].strip()
                    if p2.startswith("{") and p2.endswith("}"):
                        return p2
            except Exception:
                pass
        # General: find first { to last }
        start = s.find("{")
        end = s.rfind("}")
        if start != -1 and end != -1 and end > start:
            return s[start:end + 1]
        return None
    except Exception:
        return None


def _http_post_json(url: str, payload: Dict[str, Any], timeout: float) -> Optional[Dict[str, Any]]:
    """POST JSON and get response dict. Prefers requests, falls back to urllib.

    Any exception -> returns None (caller uses degrade fallback).
    """
    body = None
    try:
        import json as _json
        body = _json.dumps(payload).encode("utf-8")
    except Exception:
        return None

    # Prefer: requests
    try:
        import requests  # type: ignore
        r = requests.post(url, data=body, timeout=timeout,
                          headers={"Content-Type": "application/json"})
        r.raise_for_status()
        return r.json()
    except Exception:
        pass

    # Fallback: urllib (stdlib, guaranteed available)
    try:
        import urllib.request
        import urllib.error
        req = urllib.request.Request(
            url, data=body, method="POST",
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310
            raw = resp.read()
        import json as _json
        return _json.loads(raw.decode("utf-8", errors="replace"))
    except (urllib.error.URLError, TimeoutError, ValueError, OSError, Exception):
        return None


def _build_prompt(status: Dict[str, Any]) -> str:
    """Build diagnosis prompt from 6-probe snapshot.

    Tolerant: missing status fields -> use placeholder, don't crash prompt construction.
    """
    try:
        gpu = status.get("gpu", {}) or {}
        data = status.get("data", {}) or {}
        model = status.get("model", {}) or {}
        training = status.get("training", {}) or {}
        external = status.get("external", {}) or {}
        goal = status.get("goal", {}) or {}

        lines: List[str] = []
        lines.append("GPU: available=" + str(gpu.get("available", "?")) +
                     f", vram_avail_gb={gpu.get('vram_avail_gb', '?')}" +
                     f", util_pct={gpu.get('util_pct', '?')}" +
                     f", temp_c={gpu.get('temp_c', '?')}")
        lines.append("DATA: ready=" + str(data.get("ready", data.get("available", "?"))) +
                     f", size={data.get('dataset_size', data.get('size', '?'))}" +
                     f", quality={data.get('quality_score', data.get('quality', '?'))}")
        lines.append("MODEL: base=" + str(model.get("base_model_id", model.get("name", "?"))) +
                     f", max_seq_len={model.get('max_seq_len', '?')}" +
                     f", eval_prompts={model.get('eval_prompts_count', '?')}")
        lines.append("TRAINING: last_loss=" + str(training.get("last_loss", "?")) +
                     f", last_reward={training.get('last_reward', '?')}" +
                     f", attempts={training.get('attempts', training.get('training_attempts', '?'))}" +
                     f", last_checkpoint={training.get('last_checkpoint', training.get('checkpoint_path', '?'))}")
        lines.append("EXTERNAL: available=" + str(external.get("available", "?")) +
                     f", crawl_new={external.get('crawl_new_count', '?')}" +
                     f", disk_free_gb={external.get('disk', {}).get('total_gb', '?')}")
        lines.append("GOAL: target=" + str(goal.get("target_metric", goal.get("metric", "?"))) +
                     f", threshold={goal.get('target_threshold', goal.get('threshold', '?'))}" +
                     f", deadline={goal.get('deadline', '?')}")

        snapshot = "\n".join(lines)
    except Exception:
        snapshot = "(status fields unavailable)"

    # Ask LLM to output JSON
    return (
        "You are a diagnostic engine for an autonomous ML training agent (forge).\n"
        "Given the following 6-probe snapshot of the training ecosystem, return a JSON "
        "object with EXACTLY these fields:\n"
        '  - "overall_status": one of "ok"|"warning"|"critical"\n'
        '  - "findings": list of {"area": str, "severity": "info|warning|critical", '
        '"summary": str}\n'
        '  - "escalate": bool (true if human intervention required)\n'
        '  - "suggested_action": one of "wait"|"train"|"escalate"|"retrain"|'
        '"rollback"|"restart_service"\n'
        '  - "summary": one-sentence diagnosis summary\n'
        "Response rules: output ONLY the JSON object. No prose, no markdown.\n\n"
        f"Snapshot:\n{snapshot}\n"
    )


# ── degrade() rule engine ───────────────────────────────────

def degrade(status: Dict[str, Any]) -> Dict[str, Any]:
    """Degraded diagnosis when LLM is unreachable.

    Args:
        status: Sense 6-probe snapshot (gpu/data/model/training/external/goal)

    Returns:
        {overall_status, diagnosis_source, diagnosis_summary, findings,
         escalate, suggested_action}
    """
    try:
        if not isinstance(status, dict):
            status = {}

        gpu = status.get("gpu", {}) or {}
        findings: List[Dict[str, str]] = []

        # Rule 1: GPU unavailable -> critical + escalate
        if not gpu.get("available", False):
            findings.append({
                "area": "gpu",
                "severity": "critical",
                "summary": "nvidia-smi returned no data",
            })
            return {
                "overall_status": "critical",
                "diagnosis_source": "degrade",
                "diagnosis_summary": "GPU probe unavailable",
                "findings": findings,
                "escalate": True,
                "suggested_action": "escalate",
            }

        # Rule 2: VRAM < 4GB -> warning, don't train, wait first
        vram_avail = gpu.get("vram_avail_gb")
        try:
            vram_avail_f = float(vram_avail) if vram_avail is not None else None
        except (TypeError, ValueError):
            vram_avail_f = None
        if vram_avail_f is not None and vram_avail_f < 4.0:
            findings.append({
                "area": "gpu",
                "severity": "warning",
                "summary": f"VRAM low: {vram_avail_f:.1f}GB < 4GB",
            })

        # Rule 3: GPU temperature above threshold -> warning
        try:
            temp = float(gpu.get("temp_c")) if gpu.get("temp_c") is not None else None
        except (TypeError, ValueError):
            temp = None
        if temp is not None and temp >= 85.0:
            findings.append({
                "area": "gpu",
                "severity": "warning",
                "summary": f"GPU overheat: {temp:.0f}°C >= 85°C",
            })

        # Rule 4: data not ready -> warning, wait
        data = status.get("data", {}) or {}
        if data.get("ready") is False or data.get("available") is False:
            findings.append({
                "area": "data",
                "severity": "warning",
                "summary": "Training data not ready",
            })

        # Rule 5: data quality score < 0.6 -> warning
        try:
            quality = data.get("quality_score", data.get("quality"))
            quality_f = float(quality) if quality is not None else None
        except (TypeError, ValueError):
            quality_f = None
        if quality_f is not None and quality_f < 0.6:
            findings.append({
                "area": "data",
                "severity": "warning",
                "summary": f"Data quality low: {quality_f:.2f} < 0.6",
            })

        # Rule 6: too many training failure retries -> warning, leaning toward escalate
        training = status.get("training", {}) or {}
        try:
            attempts = int(training.get("attempts",
                                        training.get("training_attempts", 0)) or 0)
        except (TypeError, ValueError):
            attempts = 0
        if attempts >= 3:
            findings.append({
                "area": "training",
                "severity": "warning",
                "summary": f"Training attempts high: {attempts}",
            })

        # Aggregate
        if findings:
            severities = [f.get("severity") for f in findings]
            if "critical" in severities:
                overall = "critical"
                action = "escalate"
                escalate_flag = True
            else:
                overall = "warning"
                # Data not ready -> wait; other (gpu/temp/attempts) -> escalate is safer
                areas = {f.get("area") for f in findings}
                action = "wait" if "data" in areas and len(areas) == 1 else "escalate"
                escalate_flag = action == "escalate"
            summary = f"degrade rule engine: {len(findings)} finding(s)"
            return {
                "overall_status": overall,
                "diagnosis_source": "degrade",
                "diagnosis_summary": summary,
                "findings": findings,
                "escalate": escalate_flag,
                "suggested_action": action,
            }

        # Training completed + evaluation not done -> prefer evaluate
        # (Key fix: avoid diagnose always returning train/escalate, let evaluate chain run)
        ckpt_check = _check_unevaluated_ckpt()
        if ckpt_check.get("should_evaluate"):
            findings.append({
                "area": "checkpoint",
                "severity": "info",
                "summary": ckpt_check.get("reason", "checkpoint needs evaluation"),
            })
            return {
                "overall_status": "ok",
                "diagnosis_source": "degrade",
                "diagnosis_summary": (
                    f"evaluate pending: {ckpt_check.get('reason')} "
                    f"(ckpt={ckpt_check.get('ckpt_name')})"
                ),
                "findings": findings,
                "escalate": False,
                "suggested_action": "evaluate",
            }

        # No findings -> data ready + target not met -> train, target met -> wait
        data = status.get("data", {}) or {}
        if data.get("available") is True:
            goal = status.get("goal", {}) or {}
            targets = goal.get("targets", {}) or {}
            all_met = True
            has_target = False
            for name, spec in targets.items():
                if not isinstance(spec, dict):
                    continue
                tgt = spec.get("target")
                cur = spec.get("current")
                if tgt is None:
                    continue
                has_target = True
                # current is -1.0 (no baseline) / None -> not met; cur < tgt -> not met
                if cur in (None, -1.0):
                    all_met = False
                    break
                if isinstance(cur, (int, float)) and isinstance(tgt, (int, float)) and cur < tgt:
                    all_met = False
                    break
            if not has_target or not all_met:
                # No target defined or not met -> train
                return {
                    "overall_status": "ok",
                    "diagnosis_source": "degrade",
                    "diagnosis_summary": "Data ready, target not met — train",
                    "findings": [],
                    "escalate": False,
                    "suggested_action": "train",
                }
        return {
            "overall_status": "ok",
            "diagnosis_source": "degrade",
            "diagnosis_summary": "GPU OK, target met",
            "findings": [],
            "escalate": False,
            "suggested_action": "wait",
        }

    except Exception as e:
        # degrade itself must not crash either
        try:
            reason = f"degrade exception: {type(e).__name__}: {e}"
        except Exception:
            reason = "degrade exception"
        return {
            "overall_status": "unknown",
            "diagnosis_source": "error",
            "diagnosis_summary": reason,
            "findings": [],
            "escalate": False,
            "suggested_action": "wait",
        }


# ── LLM diagnosis path + degradation ────────────────────────────────────

def diagnose(session: Any) -> Dict[str, Any]:
    """LLM diagnosis main entry.

    Flow:
      1. Get status snapshot
      2. Build prompt, call Ollama (local 11434)
      3. Parse LLM JSON output
      4. Any failure -> degrade() fallback

    Args:
        session: SessionState instance, or bare status dict, or object with .status/.get

    Returns:
        {overall_status, diagnosis_source, diagnosis_summary, findings,
         escalate, suggested_action}
    """
    status = _get_status(session)

    # Main path: LLM
    llm_result: Optional[Dict[str, Any]] = None
    try:
        prompt = _build_prompt(status)
        for model_name in DEFAULT_LLM_MODELS:
            try:
                payload = {
                    "model": model_name,
                    "prompt": prompt,
                    "stream": False,
                    "options": {"temperature": 0.1},
                }
                resp = _http_post_json(OLLAMA_URL, payload, LLM_TIMEOUT_S)
                if not isinstance(resp, dict):
                    continue

                # Ollama /api/generate returns {"response": "...", "done": ...}
                text = resp.get("response") or resp.get("text") or ""
                json_str = _extract_json(str(text))
                if not json_str:
                    continue

                import json as _json
                try:
                    parsed = _json.loads(json_str)
                except (ValueError, TypeError):
                    continue

                if not isinstance(parsed, dict):
                    continue

                llm_result = parsed
                break
            except Exception:
                continue
    except Exception:
        llm_result = None

    if llm_result:
        try:
            # Apply _apply_data_drift_override on LLM path.
            # Fix: data hash changed -> when LLM returns evaluate, force retrain,
            # otherwise evaluating obsolete ckpt wastes compute + infinite loop.
            _llm_diag = _apply_data_drift_override({
                "overall_status": _coerce_status(llm_result.get("overall_status")),
                "diagnosis_source": "llm",
                "diagnosis_summary": str(
                    llm_result.get("summary",
                                   llm_result.get("diagnosis_summary", ""))
                )[:500],
                "findings": _coerce_findings(llm_result.get("findings", [])),
                "escalate": bool(llm_result.get("escalate", False)),
                "suggested_action": _coerce_action(
                    llm_result.get("suggested_action", "wait")
                ),
            })
            return _llm_diag
        except Exception:
            # LLM output shape abnormal -> degrade fallback
            pass

    # Degradation path
    try:
        fallback = degrade(status)
        # Guard against degrade itself raising -> wrap one layer
        if not isinstance(fallback, dict):
            raise ValueError("degrade returned non-dict")
        # Ensure fields are complete
        # Degrade path also applies override (defensive, prevent degrade internal heuristic
        # from misjudging evaluate). degrade internal _check_unevaluated_ckpt already returns
        # should_evaluate=False (because data_updated=True), but explicit override makes semantics
        # clearer + prevents future degrade changes from regressing.
        _degrade_diag = _apply_data_drift_override({
            "overall_status": _coerce_status(fallback.get("overall_status")),
            "diagnosis_source": str(fallback.get("diagnosis_source", "degrade")),
            "diagnosis_summary": str(fallback.get("diagnosis_summary", ""))[:500],
            "findings": _coerce_findings(fallback.get("findings", [])),
            "escalate": bool(fallback.get("escalate", False)),
            "suggested_action": _coerce_action(
                fallback.get("suggested_action", "wait")
            ),
        })
        return _degrade_diag
    except Exception as e:
        # Ultimate fallback: even if diagnoser itself crashes, must not crash the loop
        try:
            reason = f"diagnose fatal: {type(e).__name__}: {e}"
        except Exception:
            reason = "diagnose fatal"
        return {
            "overall_status": "unknown",
            "diagnosis_source": "error",
            "diagnosis_summary": reason,
            "findings": [],
            "escalate": False,
            "suggested_action": "wait",
        }


# ── Smoke test ─────────────────────────────────────────────────────────

if __name__ == "__main__":
    import json as _json

    class MockSession:
        """Mock compatible with ADK-style .get()."""
        def __init__(self, status: Dict[str, Any]):
            self.status = status

        def get(self, key: str, default: Any = None) -> Any:
            if key == "status":
                return self.status
            return default

    # Case 1: GPU available -> LLM path (no local model -> goes to degrade)
    s_ok = MockSession({
        "gpu": {"available": True, "vram_avail_gb": 12.0, "temp_c": 60,
                "util_pct": 30, "vram_total_gb": 16.0},
        "data": {"ready": True, "quality_score": 0.85, "dataset_size": 10000},
        "model": {"base_model_id": "qwen2.5-7b", "max_seq_len": 4096,
                  "eval_prompts_count": 100},
        "training": {"last_loss": 0.42, "last_reward": 0.7,
                     "attempts": 0, "last_checkpoint": None},
        "external": {"available": True, "crawl_new_count": 0,
                     "disk": {"total_gb": 100, "used_gb": 30}},
        "goal": {"target_metric": "accuracy", "target_threshold": 0.9,
                 "deadline": None},
    })
    r1 = diagnose(s_ok)
    print("[CASE 1 healthy] source=", r1["diagnosis_source"],
          "status=", r1["overall_status"],
          "action=", r1["suggested_action"])

    # Case 2: GPU unavailable + data not ready -> degrade warning
    s_bad = MockSession({
        "gpu": {"available": False},
        "data": {"ready": False},
        "model": {},
        "training": {},
        "external": {"available": False, "disk": {}},
        "goal": {},
    })
    r2 = diagnose(s_bad)
    assert r2["diagnosis_source"] == "degrade", "should fall back to degrade"
    assert r2["overall_status"] == "critical", f"got {r2['overall_status']}"
    assert r2["escalate"] is True
    assert r2["suggested_action"] == "escalate"
    print("[CASE 2 gpu down] OK — degraded to escalate")

    # Case 3: GPU available but VRAM low -> degrade warning
    s_low = MockSession({
        "gpu": {"available": True, "vram_avail_gb": 2.0, "temp_c": 60,
                "util_pct": 10},
        "data": {"ready": True},
        "model": {},
        "training": {},
        "external": {"available": True, "disk": {}},
        "goal": {},
    })
    r3 = diagnose(s_low)
    assert r3["diagnosis_source"] in ("degrade", "llm")
    if r3["diagnosis_source"] == "degrade":
        assert r3["overall_status"] == "warning"
    print("[CASE 3 low vram] status=", r3["overall_status"],
          "findings=", len(r3["findings"]))

    # Case 4: session=None must not crash
    r4 = diagnose(None)
    assert isinstance(r4, dict)
    assert r4["suggested_action"] in VALID_ACTIONS
    print("[CASE 4 None session] OK — fallback to degrade")

    # Case 5: direct degrade call must also be stable
    r5 = degrade({"gpu": {"available": True}})
    assert r5["suggested_action"] in VALID_ACTIONS
    print("[CASE 5 degrade direct] status=", r5["overall_status"])

    # Verify key field contract
    contract_keys = {"overall_status", "diagnosis_source", "diagnosis_summary",
                     "findings", "escalate", "suggested_action"}
    for label, r in [("r1", r1), ("r2", r2), ("r3", r3), ("r4", r4), ("r5", r5)]:
        missing = contract_keys - set(r.keys())
        assert not missing, f"{label} missing keys: {missing}"
    print("[CONTRACT] all required keys present")

    # Verify action in VALID_ACTIONS
    for label, r in [("r1", r1), ("r2", r2), ("r3", r3), ("r4", r4), ("r5", r5)]:
        assert r["suggested_action"] in VALID_ACTIONS, \
            f"{label} bad action: {r['suggested_action']}"
    print("[ACTIONS] all actions valid")

    # Print r2 JSON (for human reading)
    print("\nSample degraded output:")
    print(_json.dumps(r2, ensure_ascii=False, indent=2))

    print("\nAll smoke tests passed.")