"""
think/learn.py — experience recording

Writes training results to ~/.forge/experience.db (with lessons field for future retrieval).

Schema aligned with think/experience.py retrieval side; only quality='valid' records are queried.
All paths use try/except, fail-soft, never crash the loop.

Input contract (from agent.py run_loop):
  status: 6-probe full snapshot (produced by sense phase)
    {
      'gpu': {...},
      'data': {...},
      'model': {'production_model': str|None, ...},
      'training': {  # senses/training.py runtime state
        'active_pid': int|None, 'current_epoch': int|None,
        'current_loss': float|None, 'loss_trend': str,
      },
      'external': {...},
      'goal': {
        'base_model': str, 'primary_metric': str, 'goal_threshold': float,
        'training': {'lora_r': int, 'lora_alpha': int, 'lr': float, 'epochs': int},
      },
      'evaluation': {                  # explicit input takes priority; otherwise read from actions.evaluate
        'passed': bool, 'score': float,
        'pre_metric': float, 'post_metric': float,
      },
    }
  diagnosis: diagnosis phase output
    {
      'overall_status': 'ok'|'warning'|'critical',
      'diagnosis_source': 'llm'|'degrade'|'error',
      'findings': [{'rule': str, 'detail': str}, ...],
      'summary': str,
      'escalate': bool,
      'suggested_action': str,
    }
  actions: action chain (plan->train->evaluate->decide, each step's result)
    [{'action': str, 'result': dict, 'ts': float}, ...]

Output contract:
  {
    'written': bool,                # whether successfully persisted
    'run_id': str|None,             # primary key
    'path': str,                    # experience.db absolute path
    'error': str|None,              # failure reason (None means success)
    'lessons_summary': str|None,    # first 500 chars preview of written lessons
    'quality': 'valid'|'invalid'|None,  # quality label
  }
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import time
import uuid
from typing import Any, Dict, List, Optional


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_DEFAULT_DB_PATH = os.path.join(os.path.expanduser("~"), ".forge", "experience.db")

# Schema aligned with think/experience.py retrieval side
_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS experiences (
    run_id         TEXT    PRIMARY KEY,
    base_model_id  TEXT,
    goal_metric    TEXT,
    config_json    TEXT,
    achieved_metric REAL,
    lessons        TEXT,
    quality        TEXT    DEFAULT 'valid',
    ts             REAL,
    delta          REAL,
    pre_metric     REAL,
    training_time_s REAL,
    vram_peak_gb   REAL,
    notes          TEXT
);
"""


_COLLECTION_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS collection_experiences (
    run_id           TEXT PRIMARY KEY,
    goal_id          TEXT,
    mode             TEXT,            -- "full" | "incremental" | "partial"
    sources_json     TEXT,            -- source list used
    config_json      TEXT,            -- goal.yaml full config snapshot
    counts_json      TEXT,            -- {crawl_input, crawl_output, dedup_unique, audit_kept,
                                    --   audit_rejected, copyright_cleared, copyright_rejected,
                                    --   index_inserted, index_skipped}
    errors_json      TEXT,            -- per-stage errors (flattened)
    duration_seconds REAL,
    disk_usage_mb    REAL,
    ts               REAL,
    quality          TEXT DEFAULT 'valid',
    notes            TEXT
);
"""

_COLLECTION_INDEX_SQL = [
    "CREATE INDEX IF NOT EXISTS idx_clexp_goal_ts ON collection_experiences (goal_id, ts);",
    "CREATE INDEX IF NOT EXISTS idx_clexp_ts      ON collection_experiences (ts);",
]

_INDEX_SQL = [
    "CREATE INDEX IF NOT EXISTS idx_experiences_bgp "
    "ON experiences (base_model_id, goal_metric, quality);",
    "CREATE INDEX IF NOT EXISTS idx_experiences_ts "
    "ON experiences (ts);",
] + _COLLECTION_INDEX_SQL


# Training hyperparams from goal.training; missing keys naturally degrade dimensions for retrieval reuse
# Each action chain entry max 120 chars, prevents lessons text from blowing up
_CONFIG_KEYS = ("lora_r", "lora_alpha", "lr", "epochs", "batch_size", "max_steps")
_ACTION_PREVIEW_LEN = 120

# Lessons truncated at 8000 chars (SQLite TEXT is large enough, truncation is defensive only)
_LESSONS_MAX_LEN = 8000

# DB lock wait timeout
_DB_TIMEOUT = 10.0

# Quality judgment threshold
_GOAL_ABS_FLOOR = 0.0  # goal_threshold fallback (if unavailable, don't force invalid)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _safe_get(d: Any, *keys: str, default: Any = None) -> Any:
    """Walk nested dict keys defensively; never raise."""
    try:
        cur: Any = d
        for k in keys:
            if not isinstance(cur, dict):
                return default
            cur = cur.get(k)
        return cur if cur is not None else default
    except Exception:
        return default


def _safe_float(x: Any) -> Optional[float]:
    """Convert x to float, return None on failure."""
    try:
        if x is None:
            return None
        return float(x)
    except (TypeError, ValueError):
        return None


def _short_model_id(base_model_id: Optional[str]) -> str:
    """Compact slug for run_id, e.g. 'Qwen3-8B' -> 'qwen3_8b'."""
    if not base_model_id:
        return "unknown"
    s = str(base_model_id).lower().replace("/", "_").replace("-", "_")
    out = "".join(ch if (ch.isalnum() or ch == "_") else "" for ch in s)
    return out[:32] or "unknown"


def _build_run_id(base_model_id: Optional[str]) -> str:
    """Stable-ish unique id: ts_int_shortmodel_rand4."""
    ts_int = int(time.time())
    short = _short_model_id(base_model_id)
    rand = uuid.uuid4().hex[:4]
    return f"{ts_int}_{short}_{rand}"


def _build_config(training: Dict[str, Any]) -> Dict[str, Any]:
    """Pick 5 hyper-params from training dict; coerce to numbers when possible."""
    cfg: Dict[str, Any] = {}
    for k in _CONFIG_KEYS:
        v = training.get(k) if isinstance(training, dict) else None
        f = _safe_float(v)
        if f is not None:
            cfg[k] = f
        elif v is not None:
            cfg[k] = str(v)
    return cfg


def _build_lessons(
    diagnosis: Any,
    actions: Any,
    quality: str,
) -> str:
    """Compose lessons text from diagnosis + action chain (truncated)."""
    parts: List[str] = []

    # 1) diagnosis summary
    summary = _safe_get(diagnosis, "summary")
    if summary:
        parts.append(f"[summary] {summary}")

    # 2) diagnosis findings (each rule+detail)
    findings = _safe_get(diagnosis, "findings", default=[])
    if isinstance(findings, list):
        for f in findings[:10]:
            if not isinstance(f, dict):
                continue
            rule = f.get("rule") or f.get("id") or "?"
            detail = f.get("detail") or f.get("message") or ""
            if detail:
                parts.append(f"[finding:{rule}] {detail}")
            else:
                parts.append(f"[finding:{rule}]")

    # 3) action chain
    if isinstance(actions, list):
        for i, a in enumerate(actions[:20]):
            if not isinstance(a, dict):
                parts.append(f"[step{i}] {str(a)[:_ACTION_PREVIEW_LEN]}")
                continue
            act = a.get("action") or "?"
            res = a.get("result")
            res_str = ""
            try:
                res_str = json.dumps(res, ensure_ascii=False, default=str)
            except Exception:
                res_str = str(res) if res is not None else ""
            line = f"[step{i}:{act}] {res_str[:_ACTION_PREVIEW_LEN]}".strip()
            parts.append(line)

    # 4) quality stamp (retrieval side filters by quality)
    parts.append(f"[quality] {quality}")

    lessons = "\n".join(p for p in parts if p)
    if len(lessons) > _LESSONS_MAX_LEN:
        lessons = lessons[:_LESSONS_MAX_LEN] + "\n... (truncated)"
    return lessons


def _determine_quality(
    evaluation: Dict[str, Any],
    goal_threshold: Optional[float],
) -> str:
    """Determine quality: eval passed / target met -> valid, else invalid.

    Defaults to 'valid' when no evaluation result (can be downgraded by manual/re-eval later).
    """
    if not isinstance(evaluation, dict) or not evaluation:
        return "valid"

    passed = bool(evaluation.get("passed", False))
    if passed:
        return "valid"

    post = _safe_float(evaluation.get("post_metric"))
    score = _safe_float(evaluation.get("score"))
    achieved = post if post is not None else score

    if (
        achieved is not None
        and goal_threshold is not None
        and achieved >= goal_threshold
    ):
        return "valid"

    return "invalid"


def _extract_evaluation(status: Dict[str, Any], actions: Any) -> Dict[str, Any]:
    """Prefer explicit status evaluation, then the latest evaluate action."""
    evaluation = _safe_get(status, "evaluation", default={})
    if isinstance(evaluation, dict) and evaluation:
        return evaluation

    if isinstance(actions, list):
        for action in reversed(actions):
            if not isinstance(action, dict) or action.get("action") != "evaluate":
                continue
            result = action.get("result")
            if isinstance(result, dict) and result:
                return result
    return {}


# ---------------------------------------------------------------------------
# Core API
# ---------------------------------------------------------------------------

def record_experience(
    status: Dict[str, Any],
    diagnosis: Dict[str, Any],
    actions: list,
) -> Dict[str, Any]:
    """Write one experience record to ~/.forge/experience.db.

    All paths use try/except; on failure returns written=False, never crash the loop.
    """
    result: Dict[str, Any] = {
        "written": False,
        "run_id": None,
        "path": _DEFAULT_DB_PATH,
        "error": None,
        "lessons_summary": None,
        "quality": None,
    }

    try:
        # ── 0. Defensive: invalid input returns directly, no raise ──
        if not isinstance(status, dict):
            return {**result, "error": "status_not_dict"}
        if not isinstance(actions, list):
            actions = list(actions) if actions else []

        # ── 1. Path + directory ──
        db_path = _DEFAULT_DB_PATH
        result["path"] = db_path
        try:
            os.makedirs(os.path.dirname(db_path), exist_ok=True)
        except Exception as e:
            return {**result, "error": f"mkdir_failed: {e}"}

        # ── 2. Extract key fields (sense actual contract) ──
        training = _safe_get(status, "training", default={}) or {}
        model = _safe_get(status, "model", default={}) or {}
        goal = _safe_get(status, "goal", default={}) or {}
        goal_training = _safe_get(goal, "training", default={}) or {}
        evaluation = _extract_evaluation(status, actions)

        base_model_id = (
            _safe_get(goal, "base_model")
            or _safe_get(model, "production_model")
        )
        goal_metric = (
            _safe_get(goal, "primary_metric")
            or _safe_get(goal, "target_metric")
        )
        goal_threshold = _safe_float(_safe_get(goal, "goal_threshold"))

        # run_id: prefer status/training's own, otherwise generate
        run_id = (
            _safe_get(training, "run_id")
            or _safe_get(status, "run_id")
            or _build_run_id(base_model_id)
        )
        result["run_id"] = run_id

        # ── 3. config: from goal.training, missing keys naturally degrade ──
        config = _build_config(goal_training if isinstance(goal_training, dict) else {})
        try:
            config_json = json.dumps(config, ensure_ascii=False, sort_keys=True)
        except (TypeError, ValueError):
            config_json = "{}"

        # ── 4. metric values: evaluate action is the runtime source of truth ──
        achieved = _safe_float(_safe_get(evaluation, "post_metric"))
        if achieved is None:
            achieved = _safe_float(_safe_get(evaluation, "score"))
        if achieved is None:
            metrics = _safe_get(evaluation, "metrics", default={})
            achieved = _safe_float(metrics, goal_metric) if goal_metric else None
        if achieved is None:
            achieved = _safe_float(_safe_get(training, "last_reward"))

        pre_metric = _safe_float(_safe_get(evaluation, "pre_metric"))
        if pre_metric is None:
            pre_metric = _safe_float(_safe_get(training, "last_loss"))

        delta: Optional[float] = None
        if achieved is not None and pre_metric is not None:
            delta = achieved - pre_metric

        # ── 5. Quality judgment ──
        quality = _determine_quality(
            evaluation if isinstance(evaluation, dict) else {},
            goal_threshold,
        )
        result["quality"] = quality

        # ── 6. Lessons text ──
        lessons = _build_lessons(diagnosis, actions, quality)
        result["lessons_summary"] = lessons[:500] if lessons else None

        # ── 7. Other training metadata ──
        training_time_s = _safe_float(_safe_get(training, "training_time_s"))
        vram_peak_gb = _safe_float(_safe_get(training, "vram_peak_gb"))
        ts = time.time()
        notes = None
        try:
            ckpt = _safe_get(training, "checkpoint_path")
            if ckpt:
                notes = f"checkpoint={ckpt}"
        except Exception:
            notes = None

        # ── 8. Write to DB (independent connection, timeout prevents lock wait) ──
        try:
            conn = sqlite3.connect(db_path, timeout=_DB_TIMEOUT)
            try:
                cur = conn.cursor()
                cur.execute(_SCHEMA_SQL)
                for stmt in _INDEX_SQL:
                    try:
                        cur.execute(stmt)
                    except Exception:
                        # Index creation failure does not block insert
                        pass
                cur.execute(
                    """
                    INSERT OR REPLACE INTO experiences (
                        run_id, base_model_id, goal_metric, config_json,
                        achieved_metric, lessons, quality, ts,
                        delta, pre_metric, training_time_s, vram_peak_gb, notes
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        run_id,
                        base_model_id,
                        goal_metric,
                        config_json,
                        achieved,
                        lessons,
                        quality,
                        ts,
                        delta,
                        pre_metric,
                        training_time_s,
                        vram_peak_gb,
                        notes,
                    ),
                )
                conn.commit()
            finally:
                try:
                    conn.close()
                except Exception:
                    pass
        except sqlite3.OperationalError as e:
            # Lock / IO / disk full -> don't crash loop
            return {**result, "error": f"sqlite_operational: {e}"}
        except sqlite3.DatabaseError as e:
            return {**result, "error": f"sqlite_db: {e}"}
        except Exception as e:
            return {**result, "error": f"sqlite_unknown: {type(e).__name__}: {e}"}

        result["written"] = True
        return result

    except Exception as e:
        # Fallback: no unexpected exception should propagate
        try:
            err = f"{type(e).__name__}: {e}"
        except Exception:
            err = "unknown_exception"
        return {**result, "error": err}


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------


def record_collection_experience(
    *,
    run_id: str,
    goal_id: str,
    mode: str,
    sources: list,
    goal_config: dict,
    stage_results: dict,
    duration_seconds: float,
    disk_usage_mb: float,
    notes: str = None,
) -> Dict[str, Any]:
    """Write one collect experience to collection_experiences table.

    Input contract (from collect.py _summary):
      stage_results: {"crawl": {...}, "dedup": {...}, "audit": {...},
                      "copyright": {...}, "clean": {...}, "index": {...}}
      goal_config: goal.yaml full config
    """
    result: Dict[str, Any] = {
        "written": False,
        "run_id": run_id,
        "path": _DEFAULT_DB_PATH,
        "error": None,
    }
    try:
        db_path = _DEFAULT_DB_PATH
        result["path"] = db_path
        os.makedirs(os.path.dirname(db_path), exist_ok=True)

        # Flatten errors
        errs = []
        for stage_name, sr in stage_results.items():
            for e in sr.get("errors", []) or []:
                errs.append({"stage": stage_name, **(e if isinstance(e, dict) else {"detail": str(e)})})

        counts = {}
        for stage_name in ("crawl", "dedup", "audit", "copyright", "clean", "index"):
            sr = stage_results.get(stage_name, {})
            if sr:
                counts[f"{stage_name}_input"] = sr.get("input_count")
                counts[f"{stage_name}_output"] = sr.get("output_count")
                if "rejected_count" in sr:
                    counts[f"{stage_name}_rejected"] = sr.get("rejected_count")

        quality = "valid"
        if any(stage_results.get(s, {}).get("ok") is False for s in ("crawl", "dedup", "audit", "copyright", "clean")):
            quality = "stage_failed"
        elif errs:
            quality = "warning"

        with sqlite3.connect(db_path, timeout=_DB_TIMEOUT) as conn:
            conn.execute(_COLLECTION_SCHEMA_SQL)
            for sql in _COLLECTION_INDEX_SQL:
                conn.execute(sql)
            conn.execute(
                """INSERT OR REPLACE INTO collection_experiences
                   (run_id, goal_id, mode, sources_json, config_json, counts_json,
                    errors_json, duration_seconds, disk_usage_mb, ts, quality, notes)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    run_id, goal_id, mode,
                    json.dumps(sources, ensure_ascii=False),
                    json.dumps(goal_config, ensure_ascii=False),
                    json.dumps(counts, ensure_ascii=False),
                    json.dumps(errs, ensure_ascii=False),
                    float(duration_seconds or 0),
                    float(disk_usage_mb or 0),
                    time.time(),
                    quality,
                    notes,
                ),
            )
            conn.commit()
        result["written"] = True
        result["quality"] = quality
        result["counts"] = counts
    except Exception as e:
        result["error"] = f"{type(e).__name__}: {e}"
    return result


def lookup_collection_history(goal_id: str, *, limit: int = 10) -> List[Dict[str, Any]]:
    """Query historical collect experience for a goal (for reusing params next time)."""
    try:
        with sqlite3.connect(_DEFAULT_DB_PATH, timeout=_DB_TIMEOUT) as conn:
            conn.execute(_COLLECTION_SCHEMA_SQL)
            cur = conn.execute(
                """SELECT run_id, mode, counts_json, errors_json, duration_seconds,
                          quality, ts
                   FROM collection_experiences
                   WHERE goal_id = ?
                   ORDER BY ts DESC LIMIT ?""",
                (goal_id, limit),
            )
            cols = ["run_id", "mode", "counts_json", "errors_json",
                    "duration_seconds", "quality", "ts"]
            out = []
            for row in cur.fetchall():
                d = dict(zip(cols, row))
                try:
                    d["counts"] = json.loads(d.pop("counts_json") or "{}")
                except Exception:
                    d["counts"] = {}
                try:
                    d["errors"] = json.loads(d.pop("errors_json") or "[]")
                except Exception:
                    d["errors"] = []
                out.append(d)
            return out
    except Exception as e:
        return [{"error": str(e)}]

if __name__ == "__main__":
    fake_status = {
        "model": {"base_model_id": "Qwen3-8B"},
        "goal": {"target_metric": "sfbt_compliance", "goal_threshold": 0.5},
        "training": {
            "run_id": "demo_run_001",
            "lora_r": 16,
            "lora_alpha": 32,
            "batch_size": 8,
            "lr": 1e-4,
            "max_steps": 2000,
            "last_loss": 0.42,
            "last_reward": 0.55,
            "training_time_s": 3600.0,
            "vram_peak_gb": 13.8,
            "checkpoint_path": "/tmp/demo_ckpt",
        },
        "evaluation": {
            "level": "L1",
            "passed": True,
            "score": 0.78,
            "pre_metric": 0.20,
            "post_metric": 0.55,
        },
    }
    fake_diagnosis = {
        "overall_status": "ok",
        "diagnosis_source": "llm",
        "summary": "training data sufficient, GPU stable, ready to train",
        "findings": [
            {"rule": "vram_ok", "detail": "13.8GB / 15.6GB"},
            {"rule": "data_fresh", "detail": "+1500 samples in 24h"},
        ],
        "suggested_action": "train",
    }
    fake_actions = [
        {"action": "plan", "result": {"lora_r": 16, "lr": 1e-4}, "ts": time.time()},
        {"action": "train", "result": {"steps": 2000, "loss": 0.42}, "ts": time.time()},
        {"action": "evaluate", "result": {"level": "L1", "passed": True}, "ts": time.time()},
        {"action": "decide", "result": {"decision": "done"}, "ts": time.time()},
    ]

    out = record_experience(fake_status, fake_diagnosis, fake_actions)
    print(json.dumps(out, indent=2, ensure_ascii=False))

    # Call again to test INSERT OR REPLACE
    out2 = record_experience(fake_status, fake_diagnosis, fake_actions)
    print("\n--- second call (idempotent) ---")
    print(json.dumps({k: out2[k] for k in ("written", "run_id", "quality", "error")}, ensure_ascii=False))