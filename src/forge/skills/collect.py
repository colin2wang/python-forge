"""skills/collect.py — data collection Skill (architecture §H.1 + §F.1 contract)

Phase 1 implementation:
  - 5-stage orchestration: crawl -> dedup -> audit -> clean -> index
  - aligned with skills/train.py contract: check_preconditions + execute + structured return
  - error isolation: each stage has independent try/except
  - incremental mode by default (--full to switch)
  - disk/memory precondition gate (architecture §F.4)

Pending implementation:
  - L2 fastText / L3 Ollama spot-check (audit)
  - copyright three-stage gate (new copyright_stage.py)
  - web_crawl / api_fetch source (crawl_stage)
  - stage-level subprocess isolation (reuse _train_subprocess.py pattern)

Dependencies:
  - skills/stages/{crawl,dedup,audit,clean,index}_stage.py
  - yaml (Goal YAML parsing)
"""

from __future__ import annotations
import os
import sys
import time
import json
import shutil
import logging
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger("forge.skills.collect")

# ── Path constants ─────────────────────────────────────────────
PIPELINE_ROOT = os.path.expanduser("~/.forge/data/training")

# ── Precondition gate (architecture §F.4) ──────────────────────────────
PRECONDITION_MIN_DISK_GB = 5
PRECONDITION_MIN_FREE_RAM_MB = 512


# ── Helper ─────────────────────────────────────────────
def _import_yaml():
    """Import yaml module, return None if unavailable."""
    try:
        import yaml  # type: ignore
        return yaml
    except ImportError:
        logger.warning("PyYAML not installed; Goal YAML parse will fail")
        return None


def _resolve_goal_yaml(goal_yaml_path: str) -> Tuple[Optional[str], Optional[str], Optional[List[Dict[str, Any]]]]:
    """Read Goal YAML, return (goal_id, error, sources). On failure returns (None, error, None)"""
    yaml = _import_yaml()
    if yaml is None:
        return None, "PyYAML not installed", None
    if not os.path.isfile(goal_yaml_path):
        return None, f"goal yaml not found: {goal_yaml_path}", None
    try:
        with open(goal_yaml_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
    except Exception as e:
        return None, f"yaml parse failed: {e}", None

    goal_id = data.get("goal_id") or data.get("task_id") or os.path.splitext(os.path.basename(goal_yaml_path))[0]
    sources = (data.get("dataset", {}) or {}).get("sources") or []
    return goal_id, None, sources


def _disk_free_gb(path: str = PIPELINE_ROOT) -> float:
    """Return free disk space in GB at given path."""
    try:
        os.makedirs(path, exist_ok=True)
        return shutil.disk_usage(path).free / 1e9
    except Exception as e:
        logger.warning("disk_usage failed: %s", e)
        return 0.0


def _free_ram_mb() -> float:
    """Return free RAM in MB. Fallback to generous value if psutil unavailable."""
    try:
        import psutil  # type: ignore
        return psutil.virtual_memory().available / 1e6
    except Exception:
        # If unavailable, treat as pass (I/O failure fallback)
        return PRECONDITION_MIN_FREE_RAM_MB * 10


# ── Contract interface ─────────────────────────────────────────────
def check_preconditions(goal_yaml_path: str) -> Tuple[bool, Optional[str]]:
    """Resource check: disk >= 5GB, memory >= 512MB available.
    Returns:
        (ok, block_reason)
    """
    disk = _disk_free_gb()
    if disk < PRECONDITION_MIN_DISK_GB:
        return False, f"disk_free {disk:.1f}GB < {PRECONDITION_MIN_DISK_GB}GB"

    ram = _free_ram_mb()
    if ram < PRECONDITION_MIN_FREE_RAM_MB:
        return False, f"free_ram {ram:.0f}MB < {PRECONDITION_MIN_FREE_RAM_MB}MB"

    # Goal YAML readable
    _, err, _ = _resolve_goal_yaml(goal_yaml_path)
    if err:
        return False, err

    return True, None


def execute(goal_yaml_path: str, state: Any = None, *,
            full: bool = False, dry_run: bool = False, resume: bool = False) -> Dict[str, Any]:
    """Main execution: 5-stage orchestration

    Args:
        goal_yaml_path: Goal YAML file path
        state: SessionState (unused for now, Phase 2 connects plan_collection)
        full: True = full re-run (bypass incremental)
        dry_run: True = only parse Goal YAML, don't execute

    Returns: architecture §H.1 contract dict
    """
    started_at = time.time()
    warnings: List[str] = []

    goal_id, err, sources = _resolve_goal_yaml(goal_yaml_path)
    if err:
        return {
            "ok": False,
            "goal_id": None,
            "mode": "dry_run" if dry_run else ("full" if full else "incremental"),
            "stages": {},
            "copyright_held": 0,
            "collected_count": 0,
            "passed_quality_count": 0,
            "indexed_count": 0,
            "sources_used": [],
            "errors": [{"type": "goal_yaml", "detail": err, "recoverable": False}],
            "warnings": warnings,
            "duration_seconds": time.time() - started_at,
            "disk_usage_mb": 0.0,
        }

    sources_used = [s.get("name") or s.get("type", "?") for s in sources]

    if dry_run:
        return {
            "ok": True,
            "goal_id": goal_id,
            "mode": "dry_run",
            "stages": {},
            "copyright_held": 0,
            "collected_count": 0,
            "passed_quality_count": 0,
            "indexed_count": 0,
            "sources_used": sources_used,
            "errors": [],
            "warnings": [f"dry_run: parsed {len(sources)} sources from {goal_yaml_path}"],
            "duration_seconds": time.time() - started_at,
            "disk_usage_mb": 0.0,
        }

    # Actual execution
    from .stages import crawl, dedup, audit, clean, index
    try:
        from .stages import copyright_stage as _copyright_mod
        from .stages.copyright_stage import run as copyright_run
        COPYRIGHT_AVAILABLE = True
    except ImportError:
        COPYRIGHT_AVAILABLE = False
        copyright_run = None

    stage_results = {}

    # Resume helper — if .done marker exists and not full, skip that stage
    def _try_skip(stage_name: str, runner, *args, **kwargs):
        """If resume mode + marker exists, return cached; otherwise run runner()"""
        try:
            from forge.skills._pipeline_markers import is_done as _is_done, read_marker as _read_marker
        except ImportError:
            return runner(*args, **kwargs), False
        if resume and _is_done(goal_id, stage_name):
            cached = _read_marker(goal_id, stage_name) or {}
            skipped_result = dict(cached.get("result", {}) or {})
            if not skipped_result:
                skipped_result = {"stage": stage_name, "output_count": 0}
            skipped_result.setdefault("ok", True)   # marker exists -> equivalent to success
            skipped_result.setdefault("stage", stage_name)
            skipped_result["_skipped_via_marker"] = True
            skipped_result["_marker_ts"] = cached.get("ts")
            logger.info("resume: skip %s (marker exists)", stage_name)
            return skipped_result, True
        return runner(*args, **kwargs), False

    # Stage 1: crawl
    try:
        stage_results["crawl"], _ = _try_skip("crawl", lambda: crawl(sources, goal_id=goal_id))
    except Exception as e:
        logger.exception("crawl crashed")
        stage_results["crawl"] = {"stage": "crawl", "ok": False, "errors": [{"type": "stage_crash", "detail": str(e)}]}
    if not stage_results["crawl"].get("ok"):
        warnings.append("crawl failed, stopping pipeline")
        return _summary(goal_id, full, stage_results, sources_used, started_at, warnings)

    # Write a collection_experience (best-effort, fail-soft)
    try:
        import uuid
        from forge.think.learn import record_collection_experience
        run_id = uuid.uuid4().hex[:16]
        mode = "full" if full else "incremental"
        # Re-read goal_config (since sources already parsed)
        with open(goal_yaml_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) if (yaml := _import_yaml()) else None
        record_collection_experience(
            run_id=run_id, goal_id=goal_id, mode=mode,
            sources=sources_used,
            goal_config=cfg or {},
            stage_results=stage_results,
            duration_seconds=time.time() - started_at,
            disk_usage_mb=0.0,  # don't double-count
        )
    except Exception as e:
        logger.warning("record_collection_experience failed: %s", e)

    # Stage 2: dedup
    try:
        stage_results["dedup"], _ = _try_skip("dedup", lambda: dedup(goal_id, full=full))
    except Exception as e:
        logger.exception("dedup crashed")
        stage_results["dedup"] = {"stage": "dedup", "ok": False, "errors": [{"type": "stage_crash", "detail": str(e)}]}
    if not stage_results["dedup"].get("ok"):
        warnings.append("dedup failed, stopping pipeline")
        return _summary(goal_id, full, stage_results, sources_used, started_at, warnings)

    # Write a collection_experience (best-effort, fail-soft)
    try:
        import uuid
        from forge.think.learn import record_collection_experience
        run_id = uuid.uuid4().hex[:16]
        mode = "full" if full else "incremental"
        with open(goal_yaml_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) if (yaml := _import_yaml()) else None
        record_collection_experience(
            run_id=run_id, goal_id=goal_id, mode=mode,
            sources=sources_used,
            goal_config=cfg or {},
            stage_results=stage_results,
            duration_seconds=time.time() - started_at,
            disk_usage_mb=0.0,
        )
    except Exception as e:
        logger.warning("record_collection_experience failed: %s", e)
    if stage_results["dedup"].get("output_count", 0) == 0:
        warnings.append("dedup output is empty, nothing to audit/clean/index")
        return _summary(goal_id, full, stage_results, sources_used, started_at, warnings)

    # Write a collection_experience (best-effort, fail-soft)
    try:
        import uuid
        from forge.think.learn import record_collection_experience
        run_id = uuid.uuid4().hex[:16]
        mode = "full" if full else "incremental"
        with open(goal_yaml_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) if (yaml := _import_yaml()) else None
        record_collection_experience(
            run_id=run_id, goal_id=goal_id, mode=mode,
            sources=sources_used,
            goal_config=cfg or {},
            stage_results=stage_results,
            duration_seconds=time.time() - started_at,
            disk_usage_mb=0.0,
        )
    except Exception as e:
        logger.warning("record_collection_experience failed: %s", e)

    # Stage 3: audit
    try:
        stage_results["audit"], _ = _try_skip("audit", lambda: audit(goal_id))
    except Exception as e:
        logger.exception("audit crashed")
        stage_results["audit"] = {"stage": "audit", "ok": False, "errors": [{"type": "stage_crash", "detail": str(e)}]}
    if not stage_results["audit"].get("ok"):
        warnings.append("audit failed, stopping pipeline")
        return _summary(goal_id, full, stage_results, sources_used, started_at, warnings)

    # Write a collection_experience (best-effort, fail-soft)
    try:
        import uuid
        from forge.think.learn import record_collection_experience
        run_id = uuid.uuid4().hex[:16]
        mode = "full" if full else "incremental"
        with open(goal_yaml_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) if (yaml := _import_yaml()) else None
        record_collection_experience(
            run_id=run_id, goal_id=goal_id, mode=mode,
            sources=sources_used,
            goal_config=cfg or {},
            stage_results=stage_results,
            duration_seconds=time.time() - started_at,
            disk_usage_mb=0.0,
        )
    except Exception as e:
        logger.warning("record_collection_experience failed: %s", e)

    # Stage 3.5: copyright
    if COPYRIGHT_AVAILABLE and copyright_run:
        try:
            stage_results["copyright"], _ = _try_skip("copyright", lambda: copyright_run(goal_id))
        except Exception as e:
            logger.exception("copyright crashed")
            stage_results["copyright"] = {"stage": "copyright", "ok": False, "errors": [{"type": "stage_crash", "detail": str(e)}]}
        if not stage_results["copyright"].get("ok"):
            warnings.append("copyright failed, stopping pipeline")
            return _summary(goal_id, full, stage_results, sources_used, started_at, warnings)

    # Write a collection_experience (best-effort, fail-soft)
    try:
        import uuid
        from forge.think.learn import record_collection_experience
        run_id = uuid.uuid4().hex[:16]
        mode = "full" if full else "incremental"
        with open(goal_yaml_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) if (yaml := _import_yaml()) else None
        record_collection_experience(
            run_id=run_id, goal_id=goal_id, mode=mode,
            sources=sources_used,
            goal_config=cfg or {},
            stage_results=stage_results,
            duration_seconds=time.time() - started_at,
            disk_usage_mb=0.0,
        )
    except Exception as e:
        logger.warning("record_collection_experience failed: %s", e)
        if stage_results["copyright"].get("output_count", 0) == 0:
            warnings.append("copyright cleared 0 docs, nothing to clean/index")
            return _summary(goal_id, full, stage_results, sources_used, started_at, warnings)

    # Write a collection_experience (best-effort, fail-soft)
    try:
        import uuid
        from forge.think.learn import record_collection_experience
        run_id = uuid.uuid4().hex[:16]
        mode = "full" if full else "incremental"
        with open(goal_yaml_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) if (yaml := _import_yaml()) else None
        record_collection_experience(
            run_id=run_id, goal_id=goal_id, mode=mode,
            sources=sources_used,
            goal_config=cfg or {},
            stage_results=stage_results,
            duration_seconds=time.time() - started_at,
            disk_usage_mb=0.0,
        )
    except Exception as e:
        logger.warning("record_collection_experience failed: %s", e)

    # Stage 4: clean (read copyright output if exists)
    try:
        stage_results["clean"], _ = _try_skip("clean", lambda: clean(goal_id))
    except Exception as e:
        logger.exception("clean crashed")
        stage_results["clean"] = {"stage": "clean", "ok": False, "errors": [{"type": "stage_crash", "detail": str(e)}]}
    if not stage_results["clean"].get("ok"):
        warnings.append("clean failed, stopping pipeline")
        return _summary(goal_id, full, stage_results, sources_used, started_at, warnings)

    # Write a collection_experience (best-effort, fail-soft)
    try:
        import uuid
        from forge.think.learn import record_collection_experience
        run_id = uuid.uuid4().hex[:16]
        mode = "full" if full else "incremental"
        with open(goal_yaml_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) if (yaml := _import_yaml()) else None
        record_collection_experience(
            run_id=run_id, goal_id=goal_id, mode=mode,
            sources=sources_used,
            goal_config=cfg or {},
            stage_results=stage_results,
            duration_seconds=time.time() - started_at,
            disk_usage_mb=0.0,
        )
    except Exception as e:
        logger.warning("record_collection_experience failed: %s", e)

    # Stage 5: index
    try:
        stage_results["index"], _ = _try_skip("index", lambda: index(goal_id))
    except Exception as e:
        logger.exception("index crashed")
        stage_results["index"] = {"stage": "index", "ok": False, "errors": [{"type": "stage_crash", "detail": str(e)}]}

    # Write marker for ok stages (best-effort)
    try:
        from forge.skills._pipeline_markers import mark_done as _md
        for s_name, s_res in stage_results.items():
            if isinstance(s_res, dict) and s_res.get("ok"):
                _md(goal_id, s_name, result_meta={"ok": True, "stage": s_name,
                                                    "output_count": s_res.get("output_count", 0),
                                                    "input_count": s_res.get("input_count", 0)})
    except Exception as e:
        logger.warning("mark_done failed: %s", e)

    return _summary(goal_id, full, stage_results, sources_used, started_at, warnings)

    # Write a collection_experience (best-effort, fail-soft)
    try:
        import uuid
        from forge.think.learn import record_collection_experience
        run_id = uuid.uuid4().hex[:16]
        mode = "full" if full else "incremental"
        with open(goal_yaml_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) if (yaml := _import_yaml()) else None
        record_collection_experience(
            run_id=run_id, goal_id=goal_id, mode=mode,
            sources=sources_used,
            goal_config=cfg or {},
            stage_results=stage_results,
            duration_seconds=time.time() - started_at,
            disk_usage_mb=0.0,
        )
    except Exception as e:
        logger.warning("record_collection_experience failed: %s", e)


def _summary(goal_id: str, full: bool, stage_results: Dict[str, Any],
             sources_used: List[str], started_at: float, warnings: List[str]) -> Dict[str, Any]:
    """Assemble architecture §H.1 top-level return structure"""
    audit_r = stage_results.get("audit", {})
    index_r = stage_results.get("index", {})
    crawl_r = stage_results.get("crawl", {})
    ok = all(r.get("ok") for r in stage_results.values())
    # collected_count reflects "total count in db for target goal", not single-run inserted
    collected = index_r.get("total_in_db", index_r.get("indexed_count", 0))
    passed_q = audit_r.get("output_count", 0)
    disk_mb = 0.0
    try:
        if os.path.isdir(PIPELINE_ROOT):
            total = 0
            for root, _, files in os.walk(PIPELINE_ROOT):
                for f in files:
                    try:
                        total += os.path.getsize(os.path.join(root, f))
                    except OSError:
                        pass
            disk_mb = total / 1e6
    except Exception:
        pass
    return {
        "ok": ok,
        "goal_id": goal_id,
        "mode": "full" if full else "incremental",
        "stages": stage_results,
        "copyright_held": 0,  # Phase 2 connects
        "collected_count": collected,
        "passed_quality_count": passed_q,
        "indexed_count": collected,
        "sources_used": sources_used,
        "errors": [e for r in stage_results.values() for e in (r.get("errors") or [])],
        "warnings": warnings,
        "duration_seconds": time.time() - started_at,
        "disk_usage_mb": disk_mb,
        "input_documents": crawl_r.get("output_count", 0),
    }



# ── Locked-schema training sample synthesizer ────────────
# Synthesize 5-section CoT training rows from "annotated raw corpus" (raw_text + tag + reg + confidence).
# Core change: collect no longer only produces raw, but also directly produces
# training rows conforming to locked schema, fed into data_quality_gate as one gate.
def synthesize_responses(
    input_path: str,
    output_path: str,
    *,
    default_confidence: float = 0.92,
    default_strength: str = "strong",
    default_technique: Optional[List[str]] = None,
    source_label: str = "collect_synth",
    drop_invalid: bool = True,
) -> Dict[str, Any]:
    """Synthesize complete training responses from annotated raw + tag + reg + confidence corpus.

    Input JSONL per-line fields (field names compatible, case-insensitive):
        raw_text   / text  / content  / page_text  (any, str)
        tag        / risk_tag / category / label     (any, str, in 13 tags)
        regulation / legal_regulation / code         (any, str, in 5 regulation codes, default inferred from tag)
        confidence / conf                            (any, float, default default_confidence)
        technique  / techniques                      (any, list[str], default inferred from tag)
        strength                                    (any, str, default default_strength)
        has_boundary                                (any, bool, default False)

    Output JSONL per line:
        {prompt, response, _meta}

    Args:
        input_path:  annotated corpus JSONL
        output_path: synthesized training JSONL path
        default_confidence: default confidence (0.92 -> BLOCK)
        default_strength: default argument strength
        default_technique: default technique list
        source_label: written into _meta.source
        drop_invalid: whether to discard samples failing validate_response (default True)

    Returns:
        dict  {"ok", "input_count", "written", "dropped", "errors_sample", "by_tag"}
    """
    # Local import to avoid circular dependency
    try:
        from forge.skills.pubaudit_response_builder import (  # type: ignore
            build_training_record,
            validate_response,
        )
    except Exception:
        import os as _os, sys as _sys
        _sd = _os.path.abspath(_os.path.dirname(__file__))
        if _sd not in _sys.path:
            _sys.path.insert(0, _sd)
        from pubaudit_response_builder import (  # type: ignore
            build_training_record,
            validate_response,
        )

    if not os.path.isfile(input_path):
        return {
            "ok": False,
            "input_count": 0,
            "written": 0,
            "dropped": 0,
            "errors_sample": [{"type": "input_not_found", "detail": input_path}],
            "by_tag": {},
        }

    out_dir = os.path.dirname(os.path.abspath(output_path))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    input_count = 0
    written = 0
    dropped = 0
    errors: List[Dict[str, Any]] = []
    by_tag: Dict[str, int] = {}
    written_fp = open(output_path, "w", encoding="utf-8")

    try:
        with open(input_path, "r", encoding="utf-8") as fp:
            for line_no, line in enumerate(fp, 1):
                line = line.strip()
                if not line:
                    continue
                input_count += 1
                try:
                    rec_in = json.loads(line)
                except json.JSONDecodeError as e:
                    errors.append({"line": line_no, "type": "json", "detail": str(e)[:200]})
                    continue

                if not isinstance(rec_in, dict):
                    errors.append({"line": line_no, "type": "not_dict", "detail": type(rec_in).__name__})
                    continue

                # Field name compatibility
                raw_text = (
                    rec_in.get("raw_text")
                    or rec_in.get("text")
                    or rec_in.get("content")
                    or rec_in.get("page_text")
                    or ""
                )
                tag = (
                    rec_in.get("tag")
                    or rec_in.get("risk_tag")
                    or rec_in.get("category")
                    or rec_in.get("label")
                    or ""
                )
                tag = str(tag).strip().upper()
                regulation = (
                    rec_in.get("regulation")
                    or rec_in.get("legal_regulation")
                    or rec_in.get("code")
                )
                if regulation:
                    regulation = str(regulation).strip()
                conf_raw = (
                    rec_in.get("confidence")
                    if rec_in.get("confidence") is not None
                    else rec_in.get("conf")
                )
                try:
                    confidence = float(conf_raw) if conf_raw is not None else default_confidence
                except (TypeError, ValueError):
                    confidence = default_confidence
                technique = (
                    rec_in.get("technique")
                    or rec_in.get("techniques")
                    or default_technique
                )
                strength = rec_in.get("strength") or default_strength
                has_boundary = bool(rec_in.get("has_boundary", False))

                try:
                    rec_out = build_training_record(
                        str(raw_text),
                        risk_tag=tag,
                        legal_regulation=regulation,
                        confidence=confidence,
                        technique=technique,
                        strength=strength,
                        has_boundary=has_boundary,
                        source=source_label,
                        extra_meta={"line": line_no},
                    )
                except ValueError as e:
                    errors.append({"line": line_no, "type": "build", "detail": str(e)[:200], "tag": tag})
                    continue

                # Validate
                try:
                    resp_obj = json.loads(rec_out["response"])
                except json.JSONDecodeError as e:
                    errors.append({"line": line_no, "type": "response_json", "detail": str(e)[:200]})
                    continue
                ok, reason = validate_response(resp_obj)
                if not ok:
                    if drop_invalid:
                        dropped += 1
                        errors.append({"line": line_no, "type": "validate", "detail": reason, "tag": tag})
                        continue
                    # Don't drop but mark as warn
                    errors.append({"line": line_no, "type": "validate_warn", "detail": reason, "tag": tag})

                # Top-level 'tag' field, compatible with old data schema (record.tag == response.risk_tag)
                rec_out["tag"] = tag
                rec_out["id"] = f"{source_label}_{line_no:06d}"
                written_fp.write(json.dumps(rec_out, ensure_ascii=False) + "\n")
                written += 1
                by_tag[tag] = by_tag.get(tag, 0) + 1
    finally:
        written_fp.close()

    return {
        "ok": dropped == 0 and not any(e.get("type") in ("input_not_found", "build") for e in errors),
        "input_count": input_count,
        "written": written,
        "dropped": dropped,
        "errors_sample": errors[:20],
        "errors_total": len(errors),
        "by_tag": dict(sorted(by_tag.items())),
        "output_path": output_path,
    }


# ── CLI entry (for manual testing / systemd invocation) ─────────────
def _cli():
    """CLI entry point."""
    import argparse
    parser = argparse.ArgumentParser(description="Forge data pipeline (Phase 1)")
    parser.add_argument("--goal", required=True, help="Goal YAML path")
    parser.add_argument("--full", action="store_true", help="full re-run (default incremental)")
    parser.add_argument("--dry-run", action="store_true", help="only parse, don't execute")
    parser.add_argument("--resume", action="store_true", help="skip completed stages (.done marker)")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
                        stream=sys.stderr)  # log goes to stderr, stdout reserved for JSON

    ok, reason = check_preconditions(args.goal)
    if not ok:
        print(json.dumps({"ok": False, "error": reason}, ensure_ascii=False, indent=2))
        sys.exit(2)

    result = execute(args.goal, full=args.full, dry_run=args.dry_run, resume=args.resume)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    sys.exit(0 if result["ok"] else 1)


if __name__ == "__main__":
    _cli()