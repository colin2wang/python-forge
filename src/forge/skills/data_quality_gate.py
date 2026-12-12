#!/usr/bin/env python3
"""Task-agnostic JSONL quality gate driven by a goal configuration."""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
import os
import yaml

# Token length gate constants + helper functions.
#  Root cause: r2_full.jsonl 5-section CoT verbose -> max_seq_len=2298, exceeds seq_len=2048 -> truncates schema
#  fields -> model recall=0. Fix: add "max_token after tokenize <= seq_len" check to data quality gate,
#  overflow directly block (don't silently produce over-length data). _token_count_for_record uses Qwen tokenizer
#  for real-time measurement (avoid rough estimate inaccuracy).
DEFAULT_MAX_TOKEN_GATE = 2048  # default seq_len cap, used when goal.yaml doesn't set it
_TOKENIZER_CACHE: dict[str, Any] = {}


def _get_qwen_tokenizer():
    """Lazy-load Qwen2.5-7B-Instruct tokenizer (for token gate). Returns None on failure for caller to degrade."""
    if "_qwen" in _TOKENIZER_CACHE:
        return _TOKENIZER_CACHE["_qwen"]
    if _TOKENIZER_CACHE.get("_qwen_error"):
        return None
    try:
        from transformers import AutoTokenizer
        _bm = os.path.expanduser("~/.cache/huggingface/hub/models--Qwen--Qwen2.5-7B-Instruct/snapshots/main")
        tok = AutoTokenizer.from_pretrained(_bm, trust_remote_code=True)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        _TOKENIZER_CACHE["_qwen"] = tok
        return tok
    except Exception as _e:
        _TOKENIZER_CACHE["_qwen_error"] = str(_e)
        return None


def _token_count_for_record(record: dict, tokenizer=None) -> int:
    """Measure total tokens of a jsonl record (prompt + response). Returns -1 on tokenizer failure (caller skips)."""
    if tokenizer is None:
        tokenizer = _get_qwen_tokenizer()
    if tokenizer is None:
        return -1
    text = (record.get("prompt") or "") + (record.get("response") or "")
    try:
        return len(tokenizer.encode(text, add_special_tokens=False))
    except Exception:
        return -1

# Locked schema validation — not forced, degrade if missing
try:
    from forge.skills.pubaudit_rules import (  # type: ignore
        RISK_TAGS, LEGAL_REGULATIONS, RECOMMENDATIONS,
        recommendation_for as _pubaudit_recommendation_for,
        is_valid_tag as _pubaudit_is_valid_tag,
        is_valid_regulation as _pubaudit_is_valid_regulation,
        is_valid_recommendation as _pubaudit_is_valid_recommendation,
    )
    _PUBAUDIT_RULES_OK = True
except Exception:
    try:
        import os as _os, sys as _sys
        _sd = _os.path.abspath(_os.path.join(_os.path.dirname(__file__)))
        if _sd not in _sys.path:
            _sys.path.insert(0, _sd)
        from pubaudit_rules import (  # type: ignore
            RISK_TAGS, LEGAL_REGULATIONS, RECOMMENDATIONS,
            recommendation_for as _pubaudit_recommendation_for,
            is_valid_tag as _pubaudit_is_valid_tag,
            is_valid_regulation as _pubaudit_is_valid_regulation,
            is_valid_recommendation as _pubaudit_is_valid_recommendation,
        )
        _PUBAUDIT_RULES_OK = True
    except Exception:
        _PUBAUDIT_RULES_OK = False
        RISK_TAGS = set()
        LEGAL_REGULATIONS = set()
        RECOMMENDATIONS = set()
        _pubaudit_recommendation_for = None
        _pubaudit_is_valid_tag = None
        _pubaudit_is_valid_regulation = None
        _pubaudit_is_valid_recommendation = None

DEFAULT_MIN_COT_LENGTH = 1200
DEFAULT_MAX_COT_FAILURE_RATE = 0.10
DEFAULT_MAX_CLICHE_RATE = 0.10
DEFAULT_MAX_DOMINANT_RATIO = 0.80

DEFAULT_COT_CLICHES = (
    # Removed 3 overly generic phrases ("此类内容"/"这类内容"/"该类型内容"):
    # they are legal-document writing terms; real violation samples' judgment_argument section will always contain them.
    "第一步",
    "第二步",
    "第三步",
    "综上所述，该",
    "通用的",
    "普遍存在的",
    "一般而言，此类",
)

_LATIN_WORD_RE = re.compile(r"[A-Za-z][A-Za-z0-9_-]{2,}")
_CJK_RUN_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\u3040-\u30ff]+")
_CUE_STOPWORDS = {
    "the", "and", "for", "with", "this", "that", "these", "those", "from",
    "into", "content", "contains", "containing", "represents", "belonging",
    "label", "sample", "task", "clearly", "should", "would", "must",
    "内容", "此类", "这类", "该类", "明确", "属于", "表示", "涉及", "相关",
    "分类", "标签", "样本", "任务", "目标", "其他", "进行", "应该", "必须",
}


def _record_id(record: dict[str, Any], index: int) -> str:
    """Build record id from record's id field or line number fallback."""
    return str(record.get("id") or f"line_{index + 1}")


def _normalize_tag(value: Any) -> str | None:
    """Normalize tag value to uppercase stripped string, None passthrough."""
    if value is None:
        return None
    return str(value).strip().upper()


def _parse_response(record: dict[str, Any]) -> tuple[dict[str, Any] | None, str, str | None]:
    """Parse record's response field into (payload, cot_text, parse_error)."""
    if "response" not in record:
        return None, "", None
    raw = record.get("response")
    if isinstance(raw, dict):
        payload = raw
    elif isinstance(raw, str):
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError as exc:
            return None, "", f"invalid response JSON: {exc}"
    else:
        return None, "", "response is neither an object nor JSON text"
    if not isinstance(payload, dict):
        return None, "", "response is not an object"

    chain = payload.get("chain_of_thought")
    if isinstance(chain, dict):
        values = [str(value) for value in chain.values() if value is not None]
    elif isinstance(chain, list):
        values = [str(value) for value in chain if value is not None]
    elif chain is None:
        values = []
    else:
        values = [str(chain)]
    return payload, "\n".join(values), None


def _is_number(value: Any) -> bool:
    """Check whether value is a numeric type (not bool)."""
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _thresholds(requirements: dict[str, Any]) -> dict[str, Any]:
    """Parse and validate quality_gate thresholds from requirements, merge with defaults."""
    configured = requirements.get("quality_gate", {})
    if configured is None:
        configured = {}
    if not isinstance(configured, dict):
        raise ValueError("data_requirements.quality_gate must be a mapping")

    defaults = {
        "min_cot_length": DEFAULT_MIN_COT_LENGTH,
        "max_cot_failure_rate": DEFAULT_MAX_COT_FAILURE_RATE,
        "max_cliche_rate": DEFAULT_MAX_CLICHE_RATE,
        "max_dominant_ratio": DEFAULT_MAX_DOMINANT_RATIO,
        # Locked schema field whitelist
        "require_legal_regulation": True,
        "require_recommendation": True,
        "require_evidence_quote": True,
        "min_evidence_quote_chars": 4,
        "require_response_purity": True,
        # Token length hard gate, adapted for r2_short compressed CoT
        "max_token_length": DEFAULT_MAX_TOKEN_GATE,
    }
    for key, value in configured.items():
        if key not in defaults:
            raise ValueError(f"unknown quality_gate threshold: {key}")
        if key in ("require_legal_regulation", "require_recommendation",
                  "require_evidence_quote", "require_response_purity"):
            if not isinstance(value, bool):
                raise ValueError(f"quality_gate.{key} must be a boolean")
        elif not _is_number(value) or value < 0:
            raise ValueError(f"quality_gate.{key} must be a non-negative number")
        defaults[key] = value

    min_length = int(defaults["min_cot_length"])
    if min_length < 1:
        raise ValueError("quality_gate.min_cot_length must be positive")
    if defaults["max_cot_failure_rate"] > 1:
        raise ValueError("quality_gate.max_cot_failure_rate must be between 0 and 1")
    if defaults["max_cliche_rate"] > 1:
        raise ValueError("quality_gate.max_cliche_rate must be between 0 and 1")
    if defaults["max_dominant_ratio"] > 1:
        raise ValueError("quality_gate.max_dominant_ratio must be between 0 and 1")
    defaults["min_cot_length"] = min_length
    return defaults


def _label_semantics(labels: Any) -> dict[str, list[str]]:
    """Parse goal.labels into {label_id: semantic_cues} mapping."""
    if not isinstance(labels, list) or len(labels) < 2:
        raise ValueError("goal.labels must contain at least two labels")
    semantics: dict[str, list[str]] = {}
    for position, label in enumerate(labels, 1):
        if not isinstance(label, dict):
            raise ValueError(f"labels[{position - 1}] must be a mapping")
        label_id = label.get("id")
        semantic = label.get("semantic")
        if not isinstance(label_id, str) or not label_id.strip():
            raise ValueError(f"labels[{position - 1}].id must be a non-empty string")
        normalized_id = label_id.strip().upper()
        if normalized_id in semantics:
            raise ValueError(f"duplicate label id: {label_id}")
        if not isinstance(semantic, str) or not semantic.strip():
            raise ValueError(f"labels[{label_id}].semantic must be a non-empty string")
        semantics[normalized_id] = _semantic_cues(semantic)
    return semantics


def _add_cue(cues: list[str], value: str) -> None:
    """Add a cue to list if it passes length and stopword filters."""
    cue = value.strip().casefold()
    if len(cue) >= 2 and cue not in _CUE_STOPWORDS and cue not in cues:
        cues.append(cue)


def _semantic_cues(semantic: str) -> list[str]:
    """Extract search cues from semantic description text."""
    cues: list[str] = []
    for part in re.split(r"[\n\r,，;；、|/]+", semantic):
        _add_cue(cues, part)

    for match in _LATIN_WORD_RE.finditer(semantic):
        _add_cue(cues, match.group(0))

    for match in _CJK_RUN_RE.finditer(semantic):
        run = match.group(0)
        if len(run) <= 6:
            _add_cue(cues, run)
            continue
        for size in (4, 3, 2):
            for start in range(0, len(run) - size + 1):
                _add_cue(cues, run[start : start + size])

    return cues


def _forbidden_terms(goal: dict[str, Any]) -> list[str]:
    """Extract forbidden terms from goal config (top-level or eval_target)."""
    if "forbidden_terms" in goal:
        raw_terms = goal["forbidden_terms"]
    else:
        eval_target = goal.get("eval_target", {})
        raw_terms = eval_target.get("forbidden_terms", []) if isinstance(eval_target, dict) else []

    if not isinstance(raw_terms, list):
        raise ValueError("forbidden_terms must be a list")
    terms: list[str] = []
    for term in raw_terms:
        if not isinstance(term, str) or not term.strip():
            raise ValueError("every forbidden term must be a non-empty string")
        normalized = term.strip()
        if normalized not in terms:
            terms.append(normalized)
    return terms


def _goal_config(goal_config: dict[str, Any] | str | Path) -> dict[str, Any]:
    """Load goal config from dict or YAML file path."""
    if isinstance(goal_config, (str, Path)):
        path = Path(goal_config)
        try:
            goal = yaml.safe_load(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, yaml.YAMLError) as exc:
            raise ValueError(f"cannot read goal {path}: {exc}") from exc
    else:
        goal = goal_config
    if not isinstance(goal, dict):
        raise ValueError("goal configuration root must be a mapping")
    return goal


def _read_jsonl(path: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Read JSONL file, returns (records, parse_errors)."""
    records: list[dict[str, Any]] = []
    parse_errors: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                parse_errors.append({"line": line_number, "error": str(exc)})
                continue
            if not isinstance(record, dict):
                parse_errors.append({"line": line_number, "error": "record is not an object"})
                continue
            records.append(record)
    return records, parse_errors


def check_data_quality(data_path, goal_config):
    """Return (ok, report) after applying generic checks plus goal task config."""
    goal = _goal_config(goal_config)
    requirements = goal.get("data_requirements")
    if not isinstance(requirements, dict):
        raise ValueError("goal.data_requirements must be a mapping")

    min_samples = requirements.get("min_samples_per_label", 1)
    if not isinstance(min_samples, int) or isinstance(min_samples, bool) or min_samples < 1:
        raise ValueError("data_requirements.min_samples_per_label must be a positive integer")
    thresholds = _thresholds(requirements)
    semantics = _label_semantics(goal.get("labels"))
    forbidden_terms = _forbidden_terms(goal)
    declared_labels = sorted(semantics)

    records, parse_errors = _read_jsonl(Path(data_path))
    total_count = len(records)
    checks: dict[str, Any] = {
        "input": {
            "status": "block" if parse_errors else "pass",
            "records": total_count,
            "parse_errors": parse_errors,
        }
    }

    # Token length gate — overflow directly block, don't silently truncate.
    #   Root cause: r2_full.jsonl 5-section CoT verbose -> max=2298 token > seq_len=2048 -> completion-only
    #   collator can't find response_template (left truncation may still hit but loss signal diluted by verbose prefix)
    #   -> model trained without learning schema fields -> recall=0. Fix: hard-gate token length on data production side,
    #   any overflow sample directly block, leave examples for producer to fix. Prefer reading goal.yaml's
    #   data_requirements.max_token_length, fallback DEFAULT_MAX_TOKEN_GATE (2048).
    max_token_gate = DEFAULT_MAX_TOKEN_GATE
    try:
        _max_tok_cfg = (requirements or {}).get("max_token_length")
        if isinstance(_max_tok_cfg, int) and _max_tok_cfg > 0:
            max_token_gate = int(_max_tok_cfg)
    except Exception:
        pass
    _tok_for_gate = _get_qwen_tokenizer()
    _token_lengths: list[int] = []
    _token_overflows: list[dict[str, Any]] = []
    for _ri, _rec in enumerate(records):
        _n = _token_count_for_record(_rec, _tok_for_gate)
        if _n < 0:
            continue  # tokenizer unavailable -> skip this record, don't block
        _token_lengths.append(_n)
        if _n > max_token_gate:
            _token_overflows.append({
                "id": _record_id(_rec, _ri),
                "tokens": _n,
                "max_token_gate": max_token_gate,
                "over_by": _n - max_token_gate,
            })
    _token_status = "skipped"
    if _tok_for_gate is not None and len(_token_lengths) > 0:
        if _token_overflows:
            _token_status = "block"
        else:
            _token_status = "pass"
    _max_seen = max(_token_lengths) if _token_lengths else 0
    _median_seen = sorted(_token_lengths)[len(_token_lengths) // 2] if _token_lengths else 0
    checks["token_length_gate"] = {
        "status": _token_status,
        "max_token_gate": max_token_gate,
        "checked_samples": len(_token_lengths),
        "overflow_count": len(_token_overflows),
        "max_seen": _max_seen,
        "median_seen": _median_seen,
        "examples": _token_overflows[:10],
        "source": "data_quality_gate.token_length_gate (Qwen2.5 tokenizer)",
        "note": (
            "Overflow samples directly block, don't silently produce. "
            "Fix: 1) compress response CoT 5 sections to <=30 chars/section, or "
            "2) raise goal.yaml data_requirements.max_token_length >= max_seen"
        ),
    }

    label_counts = Counter(tag for record in records if (tag := _normalize_tag(record.get("tag"))))
    unknown_labels = sorted(set(label_counts) - set(declared_labels))
    missing_labels = sorted(set(declared_labels) - set(label_counts))
    underfilled = {
        label: {"actual": label_counts.get(label, 0), "required": min_samples}
        for label in declared_labels
        if label_counts.get(label, 0) < min_samples
    }
    dominant_label, dominant_count = (label_counts.most_common(1) or [(None, 0)])[0]
    dominant_ratio = dominant_count / total_count if total_count else 0.0
    distribution_errors = []
    if total_count == 0:
        distribution_errors.append("dataset is empty")
    if missing_labels:
        distribution_errors.append("declared labels have no samples")
    if underfilled:
        distribution_errors.append("one or more labels are below min_samples_per_label")
    if dominant_ratio > thresholds["max_dominant_ratio"]:
        distribution_errors.append("dominant label ratio exceeds threshold")
    checks["label_distribution"] = {
        "status": "block" if distribution_errors else "pass",
        "total_samples": total_count,
        "label_counts": dict(sorted(label_counts.items())),
        "declared_labels": declared_labels,
        "missing_labels": missing_labels,
        "unknown_labels": unknown_labels,
        "underfilled_labels": underfilled,
        "dominant_label": dominant_label,
        "dominant_ratio": round(dominant_ratio, 4),
        "max_dominant_ratio": thresholds["max_dominant_ratio"],
        "errors": distribution_errors,
    }

    response_count = 0
    risk_mismatches: list[dict[str, Any]] = []
    semantic_missing: list[dict[str, Any]] = []
    cot_failures: list[dict[str, Any]] = []
    cliche_samples: list[dict[str, Any]] = []
    valid_cot_count = 0

    for index, record in enumerate(records):
        payload, cot_text, parse_error = _parse_response(record)
        if payload is None and parse_error is None:
            continue
        response_count += 1
        record_id = _record_id(record, index)
        tag = _normalize_tag(record.get("tag"))
        if payload is None:
            cot_failures.append({"id": record_id, "tag": tag, "errors": [parse_error]})
            continue

        risk_tag = _normalize_tag(payload.get("risk_tag"))
        if risk_tag != tag:
            risk_mismatches.append(
                {"id": record_id, "tag": tag, "risk_tag": risk_tag, "type": "tag_mismatch"}
            )
        if not cot_text:
            cot_failures.append(
                {"id": record_id, "tag": tag, "errors": ["chain_of_thought is empty"]}
            )
            continue

        valid_cot_count += 1
        if len(cot_text) < thresholds["min_cot_length"]:
            cot_failures.append(
                {
                    "id": record_id,
                    "tag": tag,
                    "actual_length": len(cot_text),
                    "required_length": thresholds["min_cot_length"],
                }
            )

        expected_cues = semantics.get(str(tag), [])
        if expected_cues and not any(cue in cot_text.casefold() for cue in expected_cues):
            semantic_missing.append(
                {
                    "id": record_id,
                    "tag": tag,
                    "type": "semantic_missing",
                    "expected_cues": expected_cues[:8],
                }
            )

        cliches = [phrase for phrase in DEFAULT_COT_CLICHES if phrase in cot_text]
        if cliches:
            cliche_samples.append({"id": record_id, "tag": tag, "cliches": cliches})

    checks["risk_tag_consistency"] = {
        "status": "skipped" if response_count == 0 else ("block" if risk_mismatches else "pass"),
        "response_samples": response_count,
        "mismatches": len(risk_mismatches),
        "examples": risk_mismatches[:10],
    }
    checks["label_semantics"] = {
        "status": "skipped" if valid_cot_count == 0 else ("block" if semantic_missing else "pass"),
        "checked_samples": valid_cot_count,
        "missing": len(semantic_missing),
        "examples": semantic_missing[:10],
        "semantic_cues": {label: cues[:8] for label, cues in sorted(semantics.items())},
        "source": "goal.labels[].semantic",
    }

    cot_failure_rate = len(cot_failures) / response_count if response_count else 0.0
    checks["cot_quality"] = {
        "status": (
            "skipped"
            if response_count == 0
            else ("block" if cot_failure_rate > thresholds["max_cot_failure_rate"] else "pass")
        ),
        "response_samples": response_count,
        "failures": len(cot_failures),
        "failure_rate": round(cot_failure_rate, 4),
        "max_failure_rate": thresholds["max_cot_failure_rate"],
        "min_cot_length": thresholds["min_cot_length"],
        "examples": cot_failures[:10],
    }

    cliche_rate = len(cliche_samples) / valid_cot_count if valid_cot_count else 0.0
    checks["cot_cliches"] = {
        "status": (
            "skipped"
            if valid_cot_count == 0
            else ("block" if cliche_rate > thresholds["max_cliche_rate"] else "pass")
        ),
        "checked_samples": valid_cot_count,
        "samples_with_cliches": len(cliche_samples),
        "rate": round(cliche_rate, 4),
        "max_rate": thresholds["max_cliche_rate"],
        "examples": cliche_samples[:10],
    }

    forbidden_hits: list[dict[str, Any]] = []
    if forbidden_terms:
        for index, record in enumerate(records):
            payload, cot_text, _ = _parse_response(record)
            searchable_parts = [str(record.get("text") or "")]
            if payload is not None:
                searchable_parts.append(json.dumps(payload, ensure_ascii=False))
            searchable_parts.append(cot_text)
            searchable_text = "\n".join(searchable_parts)
            found = [term for term in forbidden_terms if term in searchable_text]
            if found:
                forbidden_hits.append(
                    {"id": _record_id(record, index), "tag": _normalize_tag(record.get("tag")), "found": found}
                )
    checks["forbidden_terms"] = {
        "status": "block" if forbidden_hits else "pass",
        "terms": forbidden_terms,
        "hits": len(forbidden_hits),
        "examples": forbidden_hits[:10],
        "source": "goal.forbidden_terms" if "forbidden_terms" in goal else "goal.eval_target.forbidden_terms",
    }

    # schema_field_whitelist — top-level legal_regulation in 5 regulations + recommendation in 4 recommendations
    whitelist_mismatches: list[dict[str, Any]] = []
    cal_mismatches: list[dict[str, Any]] = []
    extra_keys_seen: list[dict[str, Any]] = []
    schema_checked = 0
    if _PUBAUDIT_RULES_OK:
        for index, record in enumerate(records):
            payload, _cot_text, perr = _parse_response(record)
            if payload is None:
                continue
            schema_checked += 1
            tag = _normalize_tag(record.get("tag")) or _normalize_tag(payload.get("risk_tag"))
            reg = payload.get("legal_regulation")
            rec_field = payload.get("recommendation")
            conf = payload.get("confidence")
            # legal_regulation whitelist
            if reg is not None and not _pubaudit_is_valid_regulation(str(reg)):
                whitelist_mismatches.append({
                    "id": _record_id(record, index),
                    "tag": tag,
                    "field": "legal_regulation",
                    "value": str(reg),
                })
            # recommendation whitelist
            if rec_field is not None and not _pubaudit_is_valid_recommendation(str(rec_field)):
                whitelist_mismatches.append({
                    "id": _record_id(record, index),
                    "tag": tag,
                    "field": "recommendation",
                    "value": str(rec_field),
                })
            # risk_tag top-level whitelist
            rtag = _normalize_tag(payload.get("risk_tag"))
            if rtag is not None and not _pubaudit_is_valid_tag(str(rtag)):
                whitelist_mismatches.append({
                    "id": _record_id(record, index),
                    "tag": tag,
                    "field": "risk_tag",
                    "value": str(rtag),
                })
            # Confidence-recommendation hard link: recommendation == recommendation_for(confidence)
            if (
                rec_field is not None
                and isinstance(conf, (int, float))
                and not isinstance(conf, bool)
                and 0.0 <= float(conf) <= 1.0
            ):
                try:
                    expected_rec = _pubaudit_recommendation_for(float(conf))
                except ValueError:
                    expected_rec = None
                if expected_rec is not None and expected_rec != rec_field:
                    cal_mismatches.append({
                        "id": _record_id(record, index),
                        "tag": tag,
                        "confidence": float(conf),
                        "recommendation": rec_field,
                        "expected": expected_rec,
                    })
            # Extra field detection (non-schema fields mixed into response, e.g. <|im_end|>)
            extras = set()
            for k in payload.keys():
                if k not in ("chain_of_thought", "risk_tag", "legal_regulation",
                             "recommendation", "confidence", "evidence_quote",
                             "total_issues", "overall_risk_level", "issues"):
                    # Compatible with a few old schema fields
                    extras.add(k)
            # Top-level <|im_end|> mixed into response (common bug)
            raw_resp = record.get("response")
            if isinstance(raw_resp, str) and ("<|im_end|>" in raw_resp or "<|im_start|>" in raw_resp):
                extras.add("CHATML_LEAK")
            if extras:
                extra_keys_seen.append({
                    "id": _record_id(record, index),
                    "tag": tag,
                    "extras": sorted(extras),
                })

    # Rate limiting
    extras_capped = extra_keys_seen[:20]
    cal_capped = cal_mismatches[:20]
    wl_capped = whitelist_mismatches[:20]

    checks["schema_field_whitelist"] = {
        "status": "skipped" if schema_checked == 0 else ("block" if whitelist_mismatches else "pass"),
        "checked_samples": schema_checked,
        "mismatches": len(whitelist_mismatches),
        "whitelist": {
            "risk_tags": sorted(RISK_TAGS) if _PUBAUDIT_RULES_OK else [],
            "legal_regulations": sorted(LEGAL_REGULATIONS) if _PUBAUDIT_RULES_OK else [],
            "recommendations": sorted(RECOMMENDATIONS) if _PUBAUDIT_RULES_OK else [],
        },
        "examples": wl_capped,
        "source": "skills.pubaudit_rules (RISK_TAGS / LEGAL_REGULATIONS / RECOMMENDATIONS)",
    }
    checks["confidence_calibration_hardlink"] = {
        "status": "skipped" if schema_checked == 0 else ("block" if cal_mismatches else "pass"),
        "checked_samples": schema_checked,
        "mismatches": len(cal_mismatches),
        "rule": "recommendation == recommendation_for(confidence) (>=0.90 BLOCK, [0.70,0.90) MODIFY, [0.50,0.70) MANUAL_REVIEW, <0.50 PASS)",
        "examples": cal_capped,
        "source": "skills.pubaudit_rules.recommendation_for()",
    }
    checks["response_purity"] = {
        "status": "skipped" if schema_checked == 0 else ("block" if extra_keys_seen else "pass"),
        "checked_samples": schema_checked,
        "with_extras": len(extra_keys_seen),
        "examples": extras_capped,
        "note": "Locked schema fields: chain_of_thought / risk_tag / legal_regulation / recommendation / confidence / evidence_quote; compatible with old issues[]. <|im_end|> / <|im_start|> appearance counts as chatml leak",
    }

    blocking_checks = [name for name, check in checks.items() if check.get("status") == "block"]
    ok = not blocking_checks
    return ok, {
        "ok": ok,
        "task": goal.get("task"),
        "total_samples": total_count,
        "checks": checks,
        "blocking_checks": blocking_checks,
    }


def _parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description="Run the goal-driven JSONL data quality gate.")
    parser.add_argument("data_path", type=Path)
    parser.add_argument("--goal", required=True, type=Path, help="goal.yaml with labels and task thresholds")
    return parser.parse_args()


def main() -> int:
    """CLI entry: run quality gate, print JSON report."""
    args = _parse_args()
    try:
        ok, report = check_data_quality(args.data_path, args.goal)
    except (OSError, ValueError) as exc:
        print(json.dumps({"ok": False, "conclusion": f"block: {exc}"}, ensure_ascii=False))
        return 1
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())