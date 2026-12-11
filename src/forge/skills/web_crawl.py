#!/usr/bin/env python3
"""Collect JSONL training text from the goal-defined web search keywords."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import yaml

CRAWLER_URL = "http://100.71.164.84:8900/search"
DEFAULT_TIMEOUT_SECONDS = 90
DEFAULT_RETRIES = 3
DEFAULT_REQUEST_DELAY_SECONDS = 1.5


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for the JSONL collector."""
    parser = argparse.ArgumentParser(
        description="Collect {text,tag,source,lang} JSONL records from a goal.yaml file."
    )
    parser.add_argument("goal", type=Path, help="goal.yaml containing data_requirements.crawl_keywords")
    parser.add_argument("output", nargs="?", type=Path, help="destination JSONL path")
    parser.add_argument("--max-results", type=int, default=5, help="results requested per keyword")
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_SECONDS)
    parser.add_argument("--retries", type=int, default=DEFAULT_RETRIES)
    parser.add_argument(
        "--delay-seconds",
        type=float,
        default=DEFAULT_REQUEST_DELAY_SECONDS,
        help="polite delay between search requests",
    )
    return parser.parse_args()


def load_goal(path: Path) -> dict[str, Any]:
    """Load and validate the goal.yaml root mapping."""
    try:
        goal = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, yaml.YAMLError) as exc:
        raise ValueError(f"cannot read goal {path}: {exc}") from exc
    if not isinstance(goal, dict):
        raise ValueError("goal root must be a mapping")
    return goal


def normalize_language(value: Any, position: int) -> str:
    """Normalize and validate a language value as an ISO 639-1 lowercase code."""
    language = str(value or "").strip().lower()
    if not re.fullmatch(r"[a-z]{2}", language):
        raise ValueError(f"crawl_keywords[{position}].lang must be an ISO 639-1 code")
    return language


def keyword_specs(goal: dict[str, Any]) -> list[dict[str, Any]]:
    """Extract and validate crawl keyword specs (keyword/tag/lang/max_results) from the goal."""
    requirements = goal.get("data_requirements")
    if not isinstance(requirements, dict):
        raise ValueError("goal.data_requirements must be a mapping")

    labels = goal.get("labels")
    if not isinstance(labels, list) or not labels:
        raise ValueError("goal.labels must be a non-empty list")
    label_ids = set()
    for label in labels:
        if not isinstance(label, dict) or not isinstance(label.get("id"), str):
            raise ValueError("every goal label must have a string id")
        label_ids.add(label["id"].strip())

    languages = requirements.get("languages")
    if not isinstance(languages, list) or not languages:
        raise ValueError("goal.data_requirements.languages must be a non-empty list")
    allowed_languages = {normalize_language(language, -1) for language in languages}

    raw_keywords = requirements.get("crawl_keywords")
    if isinstance(raw_keywords, dict):
        raw_keywords = [
            {"keyword": keyword, "tag": tag}
            for keyword, tag in raw_keywords.items()
        ]
    if not isinstance(raw_keywords, list) or not raw_keywords:
        raise ValueError("goal.data_requirements.crawl_keywords must be a non-empty list")

    default_language = sorted(allowed_languages)[0]
    specs: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()
    for position, raw in enumerate(raw_keywords):
        if not isinstance(raw, dict):
            raise ValueError(f"crawl_keywords[{position}] must be a mapping")
        keyword = raw.get("keyword", raw.get("query"))
        tag = raw.get("tag", raw.get("label"))
        if not isinstance(keyword, str) or not keyword.strip():
            raise ValueError(f"crawl_keywords[{position}].keyword must be a non-empty string")
        if not isinstance(tag, str) or tag.strip() not in label_ids:
            raise ValueError(f"crawl_keywords[{position}].tag is not declared in goal.labels")
        language = normalize_language(raw.get("lang", raw.get("language", default_language)), position)
        if language not in allowed_languages:
            raise ValueError(
                f"crawl_keywords[{position}].lang {language} is not declared in data_requirements.languages"
            )
        max_results = raw.get("max_results")
        if max_results is not None and (not isinstance(max_results, int) or max_results < 1):
            raise ValueError(f"crawl_keywords[{position}].max_results must be a positive integer")
        spec = {
            "keyword": keyword.strip(),
            "tag": tag.strip(),
            "lang": language,
            "max_results": max_results,
        }
        identity = (spec["keyword"].casefold(), spec["tag"], spec["lang"])
        if identity in seen:
            raise ValueError(f"duplicate crawl keyword configuration: {spec['keyword']}")
        seen.add(identity)
        specs.append(spec)
    return specs


def search(
    keyword: str,
    max_results: int,
    timeout: float,
    retries: int,
) -> dict[str, Any]:
    """POST one search query to the crawler service with retry/backoff; {'error': msg} on failure."""
    payload = json.dumps(
        {"query": keyword, "max_results": max_results}, ensure_ascii=False
    ).encode("utf-8")
    last_error: Exception | None = None
    for attempt in range(max(1, retries)):
        request = urllib.request.Request(
            CRAWLER_URL,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                body = json.loads(response.read().decode("utf-8"))
            if not isinstance(body, dict):
                raise ValueError("crawler response root is not an object")
            return body
        except (
            urllib.error.HTTPError,
            urllib.error.URLError,
            TimeoutError,
            json.JSONDecodeError,
            ValueError,
        ) as exc:
            last_error = exc
            if attempt + 1 < retries:
                time.sleep(min(5 * (attempt + 1), 15))
    return {"error": str(last_error)}


def response_hits(body: dict[str, Any]) -> list[dict[str, Any]]:
    """Extract the hits list from a crawler response ([] on unexpected shape)."""
    hits = body.get("hits", body.get("results", []))
    return hits if isinstance(hits, list) else []


def record_from_hit(hit: dict[str, Any], spec: dict[str, Any]) -> dict[str, str] | None:
    """Project one crawler hit into a {text,tag,source,lang} record; None when too short."""
    if not isinstance(hit, dict):
        return None
    snippet = str(hit.get("snippet") or hit.get("content") or "").strip()
    title = str(hit.get("title") or "").strip()
    text = snippet if len(snippet) >= 30 else title
    if len(text) < 15:
        return None
    source = str(
        hit.get("url")
        or hit.get("link")
        or hit.get("source")
        or ""
    ).strip()
    return {
        "text": text,
        "tag": spec["tag"],
        "source": source,
        "lang": spec["lang"],
    }


def write_jsonl(records: list[dict[str, str]], output: Path) -> None:
    """Atomically write records as JSONL via a temp file + os.replace."""
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w",
        encoding="utf-8",
        dir=output.parent,
        prefix=f".{output.name}.",
        delete=False,
    ) as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
        temporary_path = Path(handle.name)
    os.replace(temporary_path, output)


def main() -> int:
    """CLI entry: crawl all goal keywords and write the JSONL output; exit code reflects result health."""
    args = parse_args()
    try:
        goal = load_goal(args.goal)
        specs = keyword_specs(goal)
        if args.max_results < 1:
            raise ValueError("--max-results must be positive")
        if args.timeout <= 0 or args.delay_seconds < 0 or args.retries < 1:
            raise ValueError("timeout/retries must be positive and delay must be non-negative")
    except ValueError as exc:
        print(f"goal error: {exc}", file=sys.stderr)
        return 2

    output = args.output or args.goal.with_name(f"{args.goal.stem}.crawl.jsonl")
    records: list[dict[str, str]] = []
    seen: set[str] = set()
    failed_queries = 0

    for position, spec in enumerate(specs):
        max_results = spec["max_results"] or args.max_results
        body = search(spec["keyword"], max_results, args.timeout, args.retries)
        if body.get("error"):
            failed_queries += 1
            print(
                f"[{spec['tag']}] {spec['keyword']}: ERROR {body['error']}",
                file=sys.stderr,
                flush=True,
            )
        else:
            hits = response_hits(body)
            accepted = 0
            for hit in hits:
                record = record_from_hit(hit, spec)
                if record is None:
                    continue
                identity = record["source"] or record["text"][:160]
                if identity in seen:
                    continue
                seen.add(identity)
                records.append(record)
                accepted += 1
            print(
                f"[{spec['tag']}] {spec['keyword']}: {len(hits)} hits, {accepted} new",
                flush=True,
            )
        if position + 1 < len(specs) and args.delay_seconds:
            time.sleep(args.delay_seconds)

    try:
        write_jsonl(records, output)
    except OSError as exc:
        print(f"cannot write output {output}: {exc}", file=sys.stderr)
        return 2

    print(f"collected {len(records)} records -> {output}", flush=True)
    if not records:
        print("crawler produced no usable records", file=sys.stderr)
        return 1
    if failed_queries:
        print(f"warning: {failed_queries}/{len(specs)} keyword searches failed", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
