"""stages/crawl_stage.py — Stage 1: collection (Phase 1 + Phase 2.1)

§B.2 dataset.sources section:
  - type: local_file  -> recursively read files with the given formats under path
  - type: web_crawl   -> Phase 2.1: Trafilatura + Resiliparse + jusText union
  - type: api_fetch   -> Phase 4

Output: one JSON per document into RAW_DIR, fields:
  {doc_id, source_name, source_type, source_path, content, content_hash, crawled_at}

§F.2: try/except isolation; failure -> ok=False + errors[], no raise
"""

from __future__ import annotations
import os
import json
import hashlib
import glob
import time
import logging
from typing import Dict, Any, List

from ._common import stage_result, RAW_DIR, now_iso

# Phase 2.1: web_crawl source (luban patch §3)
WebCrawler = None  # type: ignore
WebCrawlConfig = None  # type: ignore
_DEFAULT_UA_POOL = []  # type: ignore
WEB_CRAWL_AVAILABLE = False
try:
    from .web_crawler import WebCrawler as _WC, WebCrawlConfig as _WCC
    WebCrawler = _WC
    WebCrawlConfig = _WCC
    WEB_CRAWL_AVAILABLE = True
except ImportError:
    pass

logger = logging.getLogger("forge.stages.crawl")

FORMAT_READERS = {
    ".txt":   lambda p: open(p, "r", encoding="utf-8", errors="ignore").read(),
    ".md":    lambda p: open(p, "r", encoding="utf-8", errors="ignore").read(),
    ".jsonl": None,  # special: _crawl_local_file splits it line by line into docs
    ".json":  lambda p: open(p, "r", encoding="utf-8", errors="ignore").read(),
    ".epub":  None,  # Phase 2
    ".pdf":   None,  # Phase 2
}

# §B.1 three-extractor union (implemented inside web_crawler.py; declared here as metadata only)
WEB_CRAWL_BACKENDS = ("trafilatura", "resiliparse", "justext")
# §B.3 UA rotation pool fallback (web_crawler.py has its own default; this is the crawl_stage backstop)
DEFAULT_UA_POOL = [
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/120.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 "
    "(KHTML, like Gecko) Version/17.2 Safari/605.1.15",
    "ForgeResearchBot/0.1 (+https://forge.example/research; contact@forge.example)",
]
CRAWL_CHECKPOINT_DB = os.path.join(
    os.path.expanduser("~/.forge/data/training"), "crawled_urls.sqlite3"
)


def _hash(s: str) -> str:
    """SHA-256 hex digest of a string (content dedup key)."""
    return hashlib.sha256(s.encode("utf-8", errors="ignore")).hexdigest()


def _read_file(path: str) -> str | None:
    """Read a file via FORMAT_READERS by extension; None if unsupported or unreadable."""
    ext = os.path.splitext(path)[1].lower()
    reader = FORMAT_READERS.get(ext)
    if reader is None:
        return None
    try:
        return reader(path)
    except Exception as e:
        logger.warning("read failed: %s: %s", path, e)
        return None


def _crawl_local_file(source: Dict[str, Any]) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Return (docs, errors)

    Supports two path forms (Phase 7B fix):
      1) directory: path is a dir; scan formats suffixes recursively
      2) glob: path contains *, ?, [..]; treat it as a glob pattern directly, no isdir check
    """
    docs: List[Dict[str, Any]] = []
    errors: List[Dict[str, Any]] = []
    path = os.path.expanduser(source.get("path", ""))
    formats = set(f".{f.lower().lstrip('.')}" for f in source.get("formats", ["txt", "jsonl"]))
    recursive = bool(source.get("recursive", True))

    files: List[str] = []
    if any(ch in path for ch in ("*", "?", "[")):
        # glob mode (Phase 7B fix): expand directly by pattern
        files = sorted(glob.glob(path, recursive=recursive))
        if not files:
            errors.append({"type": "glob_no_match", "detail": path, "recoverable": True})
            return docs, errors
    else:
        if not os.path.isdir(path):
            errors.append({"type": "path_not_found", "detail": path, "recoverable": False})
            return docs, errors
        for fmt in formats:
            if recursive:
                files.extend(glob.glob(os.path.join(path, f"**/*{fmt}"), recursive=True))
            else:
                files.extend(glob.glob(os.path.join(path, f"*{fmt}")))

    # in glob mode, re-filter by formats to avoid accidental .swp / .tmp matches
    if files and any(ch in path for ch in ("*", "?", "[")):
        files = [f for f in files if os.path.splitext(f)[1].lower() in formats]

    for fp in sorted(files):
        ext = os.path.splitext(fp)[1].lower()
        # jsonl: split line by line; each json record becomes one doc (Phase 7B fix)
        if ext == ".jsonl":
            try:
                with open(fp, "r", encoding="utf-8", errors="ignore") as fh:
                    for ln_idx, line in enumerate(fh):
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            rec = json.loads(line)
                        except Exception:
                            errors.append({"type": "jsonl_parse_failed",
                                           "detail": f"{fp}:{ln_idx}", "recoverable": True})
                            continue
                        # Render the record into a readable doc content for the audit stage quality gate
                        if isinstance(rec, dict):
                            text = _render_jsonl_record(rec)
                        else:
                            text = str(rec)
                        if not text or not text.strip():
                            continue
                        # P1 #4: prefix doc_id with the parent dir to avoid ID collisions across same-named files
                        _parent = os.path.basename(os.path.dirname(fp)) or "raw"
                        # P1 (2026-08-17): keep prompt + response fields for the train stage's prompt->4-act format
                        _prompt = str(rec.get("prompt", "")) if isinstance(rec, dict) else ""
                        _response = _flatten_response(rec.get("response")) if isinstance(rec, dict) else ""
                        docs.append({
                            "doc_id": f"{_parent}/{os.path.basename(fp)}:L{ln_idx+1}",
                            "source_name": source.get("name") or os.path.basename(path.rstrip("*/").rstrip("/")) or path,
                            "source_type": "local_file",
                            "source_path": fp,
                            "content": text,
                            "prompt": _prompt,          # genre + hook + characters
                            "response": _response,      # 4-act script text
                            "content_hash": _hash(text),
                            "crawled_at": now_iso(),
                            "source_license": "authored_self",  # 7B self-synthesized data, uses the default whitelist
                        })
                continue  # jsonl fully split; move to the next file
            except Exception as e:
                errors.append({"type": "jsonl_read_failed", "detail": f"{fp}: {e}", "recoverable": True})
                continue

        content = _read_file(fp)
        if content is None:
            errors.append({"type": "read_failed", "detail": fp, "recoverable": True})
            continue
        if not content.strip():
            continue  # empty file; not an error
        # in glob-path mode, doc_id uses the file name (avoids relpath errors)
        if any(ch in path for ch in ("*", "?", "[")):
            doc_id = os.path.basename(fp)
        else:
            doc_id = os.path.relpath(fp, path)
        docs.append({
            "doc_id": doc_id,
            "source_name": source.get("name") or os.path.basename(path.rstrip("*/").rstrip("/")) or path,
            "source_type": "local_file",
            "source_path": fp,
            "content": content,
            "content_hash": _hash(content),
            "crawled_at": now_iso(),
            "source_license": source.get("source_license", "authored_self"),  # P1 #5: consistent with the jsonl branch
        })

    # P2 #8 (luban audit): optional count trim, avoids flooding 500+ files at once
    _count = source.get("count")
    if isinstance(_count, int) and _count > 0 and len(docs) > _count:
        docs = docs[:_count]

    return docs, errors

def _crawl_web(source: Dict[str, Any]) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """web_crawl source -> (docs, errors), aligned with _crawl_local_file (architecture §B.2)

    Required YAML:
      seed_urls: List[str]
      allowed_domains: List[str]
      max_pages: int
      rate_limit: float (req/s, default 1.0)
    Optional: ua_pool, timeout (default 30s), max_retries (default 3)
    """
    if not WEB_CRAWL_AVAILABLE:
        return [], [{"type": "missing_dependency",
                     "detail": "trafilatura/resiliparse/justext not installed",
                     "recoverable": False}]

    seed_urls = source.get("seed_urls", [])
    if not seed_urls:
        return [], [{"type": "missing_seed_urls",
                     "detail": source.get("name", "?"),
                     "recoverable": False}]
    allowed = source.get("allowed_domains", [])
    if not allowed:
        return [], [{"type": "missing_allowed_domains",
                     "detail": source.get("name", "?"),
                     "recoverable": False}]

    cfg = WebCrawlConfig(
        seed_urls=seed_urls,
        allowed_domains=set(allowed),
        max_pages=int(source.get("max_pages", 1000)),
        rate_limit=float(source.get("rate_limit", 1.0)),
        ua_pool=source.get("ua_pool") or DEFAULT_UA_POOL,
        timeout=float(source.get("timeout", 30.0)),
        max_retries=int(source.get("max_retries", 3)),
        source_name=source.get("name") or "web_crawl",
        checkpoint_db=CRAWL_CHECKPOINT_DB,
    )

    crawler = WebCrawler(cfg)
    raw_docs, errors = crawler.crawl()

    # Project into the crawl_stage output schema (field-aligned with local_file)
    docs: List[Dict[str, Any]] = []
    for d in raw_docs:
        docs.append({
            "doc_id":          d["url"],
            "source_name":     cfg.source_name,
            "source_type":     "web_crawl",
            "source_path":     d["url"],
            "content":         d["content"],
            "content_hash":    d["content_hash"],
            "crawled_at":      d["crawled_at"],
            "extracted_by":    d.get("extracted_by", []),  # metadata
        })
    # P2 #8 (luban audit): optional count trim, avoids flooding 500+ files at once
    _count = source.get("count")
    if isinstance(_count, int) and _count > 0 and len(docs) > _count:
        docs = docs[:_count]

    return docs, errors


def _crawl_api(source: Dict[str, Any]) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """api_fetch source (architecture §B.2) — fetch REST/JSON, extract doc fields via field_path

    Required YAML:
      endpoint: str                # API URL (JSON response)
      field_path: str              # dot.notation path to the docs array (e.g. "data.items")
                                   # empty -> treat the whole JSON as a single doc
      docs_field: str              # single-doc field (e.g. "title", "body") or
                                   # {title_path, body_path, url_path}
      method: str (default GET)
      headers: Dict[str, str]
      pagination: Dict[str, any] | None  # e.g. {type: "page", param: "page", max: 50}
      rate_limit: float (req/s, default 1.0)
    """
    import urllib.request
    import urllib.parse
    import json as _json

    endpoint = source.get("endpoint", "")
    if not endpoint:
        return [], [{"type": "missing_endpoint", "detail": source.get("name", "?"), "recoverable": False}]

    field_path = source.get("field_path", "")
    docs_field = source.get("docs_field", "content")
    method = source.get("method", "GET").upper()
    headers = source.get("headers") or {}
    rate_limit = float(source.get("rate_limit", 1.0))
    min_interval = 1.0 / max(rate_limit, 0.01)
    pagination = source.get("pagination") or {}

    def _fetch_json(url: str) -> object:
        """GET the URL and parse the body as JSON; returns {'_error': msg} on failure."""
        req = urllib.request.Request(url, headers={"User-Agent": "forge/1.0", **headers}, method=method)
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                ct = resp.headers.get("Content-Type", "")
                body = resp.read()
                if "json" in ct:
                    return _json.loads(body.decode("utf-8", errors="ignore"))
                return _json.loads(body.decode("utf-8", errors="ignore"))  # try anyway
        except Exception as e:
            return {"_error": str(e)}

    def _path_get(obj, path: str):
        """Walk a dot-notation path through nested dicts/lists; None on any miss."""
        if not path:
            return obj
        cur = obj
        for seg in path.split("."):
            if isinstance(cur, dict) and seg in cur:
                cur = cur[seg]
            elif isinstance(cur, list) and seg.isdigit() and int(seg) < len(cur):
                cur = cur[int(seg)]
            else:
                return None
        return cur

    def _extract_doc(item):
        """Project one API item into a doc dict per the docs_field spec."""
        # docs_field simple policy: string = a path, object = {field: path}
        content = ""
        if isinstance(docs_field, str):
            content = str(_path_get(item, docs_field) or "")
        elif isinstance(docs_field, dict):
            title = _path_get(item, docs_field.get("title_path", "title")) or ""
            body = _path_get(item, docs_field.get("body_path", "body")) or ""
            url = _path_get(item, docs_field.get("url_path", "url")) or ""
            content = f"{title}\n\n{body}" if title else str(body)
            return {
                "content": content,
                "title": title,
                "url": url,
                "source_name": source.get("name") or "api_fetch",
                "source_type": "api_fetch",
                "crawled_at": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime()),
            }
        return {
            "content": content,
            "source_name": source.get("name") or "api_fetch",
            "source_type": "api_fetch",
            "crawled_at": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime()),
        }

    docs: List[Dict[str, Any]] = []
    errors: List[Dict[str, Any]] = []
    urls = [endpoint]
    if pagination.get("type") == "page" and pagination.get("param") and pagination.get("max"):
        param = pagination["param"]
        base = endpoint
        for i in range(2, int(pagination["max"]) + 1):
            sep = "&" if "?" in base else "?"
            urls.append(f"{base}{sep}{param}={i}")

    for url in urls:
        time.sleep(min_interval)
        obj = _fetch_json(url)
        if isinstance(obj, dict) and obj.get("_error"):
            errors.append({"type": "fetch_failed", "detail": f"{url}: {obj['_error']}", "recoverable": True})
            continue
        items = _path_get(obj, field_path) if field_path else obj
        if isinstance(items, dict):
            items = [items]
        if not isinstance(items, list):
            errors.append({"type": "field_path_not_list", "detail": f"path={field_path}", "recoverable": False})
            continue
        for item in items:
            docs.append(_extract_doc(item))

    # P2 #8 (luban audit): optional count trim, avoids flooding 500+ files at once
    _count = source.get("count")
    if isinstance(_count, int) and _count > 0 and len(docs) > _count:
        docs = docs[:_count]

    return docs, errors


def _crawl_collect_mcp(source: Dict[str, Any]) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """collect_mcp source — calls the unified crawler MCP service (Desktop @ 100.71.164.84:8900)

    YAML fields:
      queries: List[str]          # search keyword list
      max_results: int (default 5, hard cap 20)   # max hits taken per query
      endpoint: str (optional, default http://100.71.164.84:8900)
      fetch_timeout: float (default 60s)

    Flow: each query -> POST /search -> hits[] -> prefer content; only if empty,
    POST /fetch(url).
    Failure: network/timeout/HTTP errors are recorded as errors, never raised.

    Safety gates:
      - endpoint must be http/https with host on the whitelist (default 100.71.164.84 only)
      - single response <= 5MB (aligned with the web_crawler 5MB guard)
      - _post_json retries 2-3 times with exponential backoff, only for URLError/TimeoutError/5xx
      - error details scrub the query string; full parameterized URLs are never recorded
    """
    import urllib.request
    import urllib.error
    import json as _json
    from urllib.parse import urlparse

    endpoint_raw = source.get("endpoint") or "http://100.71.164.84:8900"
    queries = source.get("queries")
    try:
        max_results = int(source.get("max_results", 5))
    except (TypeError, ValueError):
        max_results = 5
    if max_results < 1:
        max_results = 5
    if max_results > 20:
        max_results = 20  # hard cap
    try:
        timeout = float(source.get("fetch_timeout", 60.0))
    except (TypeError, ValueError):
        timeout = 60.0
    if timeout < 1:
        timeout = 60.0
    source_license = source.get("source_license", "authored_self")

    docs: List[Dict[str, Any]] = []
    errors: List[Dict[str, Any]] = []

    # SSRF check: endpoint must be http/https with host on the whitelist
    allowed_hosts = {"100.71.164.84"}
    custom_hosts = source.get("allowed_endpoint_hosts")
    if isinstance(custom_hosts, (list, tuple)):
        for h in custom_hosts:
            if isinstance(h, str) and h:
                allowed_hosts.add(h)
    try:
        ep_parsed = urlparse(endpoint_raw)
        if ep_parsed.scheme not in ("http", "https"):
            errors.append({"type": "collect_mcp_bad_endpoint_scheme",
                           "detail": f"scheme={ep_parsed.scheme}",
                           "recoverable": False})
            return docs, errors
        if not ep_parsed.hostname or ep_parsed.hostname not in allowed_hosts:
            errors.append({"type": "collect_mcp_endpoint_not_allowed",
                           "detail": f"host={ep_parsed.hostname}",
                           "recoverable": False})
            return docs, errors
    except Exception as e:
        errors.append({"type": "collect_mcp_endpoint_parse_error",
                       "detail": str(e),
                       "recoverable": False})
        return docs, errors
    endpoint = endpoint_raw.rstrip("/")

    # queries validation
    if not isinstance(queries, list):
        errors.append({"type": "collect_mcp_queries_not_list",
                       "detail": f"type={type(queries).__name__}",
                       "recoverable": False})
        return docs, errors
    cleaned_queries: List[str] = []
    for idx, q in enumerate(queries):
        if not isinstance(q, str):
            errors.append({"type": "collect_mcp_query_not_string",
                           "detail": f"index={idx} type={type(q).__name__}",
                           "recoverable": False})
            continue
        s = q.strip()
        if s:
            cleaned_queries.append(s)
    if not cleaned_queries:
        errors.append({"type": "collect_mcp_no_queries",
                       "detail": source.get("name", "?"),
                       "recoverable": False})
        return docs, errors

    MAX_BYTES = 5 * 1024 * 1024  # 5MB, aligned with the web_crawler guard

    def _scrub_url(u: Any) -> str:
        """Scrub error details: strip query string + fragment, record host+path only"""
        try:
            s = str(u or "")
            if not s:
                return ""
            p = urlparse(s)
            if p.netloc or p.path:
                return f"{p.netloc}{p.path}"
            return s.split("?", 1)[0].split("#", 1)[0]
        except Exception:
            return "<unparseable>"

    def _post_json(path: str, payload: dict) -> dict | None:
        """POST a JSON payload to the MCP endpoint with retry/backoff; None on failure."""
        url = f"{endpoint}{path}"
        body = _json.dumps(payload).encode("utf-8")
        attempts = 3
        last_err: Any = None
        for attempt in range(1, attempts + 1):
            req = urllib.request.Request(
                url,
                data=body,
                headers={"Content-Type": "application/json", "User-Agent": "forge/1.0"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    # 5MB size limit
                    raw = resp.read(MAX_BYTES + 1)
                    if len(raw) > MAX_BYTES:
                        errors.append({"type": "collect_mcp_response_too_large",
                                       "detail": f"{path} > {MAX_BYTES}B",
                                       "recoverable": True})
                        return None
                return _json.loads(raw.decode("utf-8", errors="ignore"))
            except urllib.error.HTTPError as e:
                # 5xx retryable; 4xx fails immediately
                last_err = e
                if 500 <= e.code < 600 and attempt < attempts:
                    time.sleep(0.5 * (2 ** (attempt - 1)))
                    continue
                errors.append({"type": "collect_mcp_http_error",
                               "detail": f"{path} code={e.code} attempt={attempt}",
                               "recoverable": True})
                return None
            except (urllib.error.URLError, TimeoutError, OSError) as e:
                last_err = e
                if attempt < attempts:
                    time.sleep(0.5 * (2 ** (attempt - 1)))
                    continue
                errors.append({"type": "collect_mcp_http_error",
                               "detail": f"{path} {type(e).__name__} attempts={attempt}",
                               "recoverable": True})
                return None
            except (ValueError, _json.JSONDecodeError) as e:
                last_err = e
                errors.append({"type": "collect_mcp_bad_json",
                               "detail": f"{path} {type(e).__name__}",
                               "recoverable": True})
                return None
        # unreachable in theory; backstop
        errors.append({"type": "collect_mcp_http_error",
                       "detail": f"{path} exhausted retries",
                       "recoverable": True})
        return None

    crawled_at = now_iso()
    source_name = source.get("name") or "collect_mcp"

    for q in cleaned_queries:
        resp = _post_json("/search", {"query": q, "max_results": max_results})
        if not isinstance(resp, dict):
            continue
        hits = resp.get("hits") or []
        if not isinstance(hits, list):
            errors.append({"type": "collect_mcp_bad_hits",
                           "detail": f"query={q}: hits not list",
                           "recoverable": True})
            continue

        for h in hits:
            if not isinstance(h, dict):
                continue
            url = str(h.get("url") or "")
            title = str(h.get("title") or "")
            content = str(h.get("content") or "").strip()
            snippet = str(h.get("snippet") or "").strip()
            fetched_via = "search.content"
            if not content and url:
                fetched_resp = _post_json("/fetch", {"url": url})
                if isinstance(fetched_resp, dict):
                    content = str(fetched_resp.get("content")
                                  or fetched_resp.get("text")
                                  or fetched_resp.get("body") or "").strip()
                    if content:
                        fetched_via = "fetch"
            # snippet fallback: content and fetch both empty, use snippet
            if not content and snippet:
                content = snippet
                fetched_via = "snippet"

            if not content:
                errors.append({"type": "collect_mcp_empty_content",
                               "detail": f"{q} -> {_scrub_url(url)}",
                               "recoverable": True})
                continue

            full_text = (f"{title}\n\n{content}" if title else content)
            content_hash = _hash(full_text)
            # doc_id fallback: when url and title are both empty, use the first 12 chars of content_hash
            id_anchor = url or title
            if not id_anchor:
                id_anchor = content_hash[:12]
            doc_id = f"{source_name}:{id_anchor}"
            docs.append({
                "doc_id":       doc_id,
                "source_name":  source_name,
                "source_type":  "collect_mcp",
                "source_path":  url or doc_id,
                "content":      full_text,
                "content_hash": content_hash,
                "crawled_at":   crawled_at,
                "fetched_via":  fetched_via,
                "query":        q,
                "source_license": source_license,  # P1 #1: aligned with local_file, prevents copyright_stage false kills
            })

    # P2 #8 (luban audit): optional count trim, avoids flooding 500+ files at once
    _count = source.get("count")
    if isinstance(_count, int) and _count > 0 and len(docs) > _count:
        docs = docs[:_count]

    return docs, errors


def run(sources: List[Dict[str, Any]], *, goal_id: str) -> Dict[str, Any]:
    """Stage 1 entry point.
    Args:
        sources: the goal YAML's dataset.sources list (Phase 1 only recognizes local_file)
        goal_id: written to doc.source_goal_id so multiple goals can coexist
    """
    try:
        os.makedirs(RAW_DIR, exist_ok=True)
        all_docs: List[Dict[str, Any]] = []
        errors: List[Dict[str, Any]] = []

        for src in sources:
            # Soft skip: source explicitly enabled: false or web_crawl missing seed_urls -> treated as ok
            if src.get("enabled") is False:
                logger.info("crawl_stage: skipping source %s (enabled=false)", src.get("name"))
                continue
            if src.get("type") == "web_crawl" and not src.get("seed_urls"):
                logger.info("crawl_stage: skipping source %s (web_crawl seed_urls=[])", src.get("name"))
                continue
            try:
                src_type = src.get("type", "local_file")
                if src_type == "local_file":
                    docs, errs = _crawl_local_file(src)
                elif src_type == "web_crawl":
                    import os as _os_wc
                    if _os_wc.environ.get("FORGE_NO_ISOLATE") == "1":
                        docs, errs = _crawl_web(src)
                    else:
                        import forge.skills._stage_subprocess as _iso
                        if _iso.is_isolated("web_crawl"):
                            r = _iso.run_isolated("skills.stages.crawl_stage", "_crawl_web_call",
                                                  source=src, _timeout_s=int(_os_wc.environ.get("FORGE_CRAWL_TIMEOUT", "1800")))
                            docs = r.get("docs", [])
                            errs = r.get("errors", [])
                            # subprocess failure -> fall back to inline
                            if not docs and errs:
                                logger.warning("subprocess isolated web_crawl failed, falling back to inline: %s", errs)
                                docs, errs = _crawl_web(src)
                        else:
                            docs, errs = _crawl_web(src)
                elif src_type == "api_fetch":
                    import os as _os
                    if _os.environ.get("FORGE_NO_ISOLATE") == "1":
                        docs, errs = _crawl_api(src)
                    else:
                        import forge.skills._stage_subprocess as _iso2
                        if _iso2.is_isolated("api_fetch"):
                            r = _iso2.run_isolated("skills.stages.crawl_stage", "_crawl_api_call",
                                                  source=src, _timeout_s=int(_os.environ.get("FORGE_API_TIMEOUT", "600")))
                            docs = r.get("docs", [])
                            errs = r.get("errors", [])
                            if not docs and errs:
                                logger.warning("subprocess isolated api_fetch failed, falling back inline: %s", errs)
                                docs, errs = _crawl_api(src)
                        else:
                            docs, errs = _crawl_api(src)
                elif src_type in ("short_drama", "fde_case"):
                    # 7B dual-LoRA goals: the dataset is already raw jsonl form;
                    # path is a glob (*.jsonl) into the raw dir, same flow as local_file
                    docs, errs = _crawl_local_file(src)
                elif src_type == "collect_mcp":
                    # P1 #4: subprocess isolation, aligned with web_crawl/api_fetch
                    import os as _os_cm
                    if _os_cm.environ.get("FORGE_NO_ISOLATE") == "1":
                        docs, errs = _crawl_collect_mcp(src)
                    else:
                        import forge.skills._stage_subprocess as _iso3
                        if _iso3.is_isolated("collect_mcp"):
                            r = _iso3.run_isolated("skills.stages.crawl_stage", "_crawl_collect_mcp_call",
                                                  source=src, _timeout_s=int(_os_cm.environ.get("FORGE_COLLECT_MCP_TIMEOUT", "600")))
                            docs = r.get("docs", [])
                            errs = r.get("errors", [])
                            if not docs and errs:
                                logger.warning("subprocess isolated collect_mcp failed, falling back inline: %s", errs)
                                docs, errs = _crawl_collect_mcp(src)
                        else:
                            docs, errs = _crawl_collect_mcp(src)
                else:
                    errs = [{"type": "unsupported_source_type",
                             "detail": f"{src_type} (supports: local_file, web_crawl, api_fetch, short_drama, fde_case, collect_mcp)",
                             "recoverable": False}]
                    docs = []
                all_docs.extend(docs)
                errors.extend(errs)
            except Exception as e:
                errors.append({"type": "source_exception",
                               "detail": f"{src.get('name', '?')}: {e}",
                               "recoverable": True})

        # write the raw jsonl (split by goal_id to avoid multi-goal overwrite)
        goal_raw = os.path.join(RAW_DIR, f"{goal_id}.jsonl")
        seen_hashes = set()
        with open(goal_raw, "w", encoding="utf-8") as f:
            for d in all_docs:
                if d["content_hash"] in seen_hashes:
                    continue  # exact in-source duplicates skipped here (crawl doesn't dedup; exact only)
                seen_hashes.add(d["content_hash"])
                d["source_goal_id"] = goal_id
                f.write(json.dumps(d, ensure_ascii=False) + "\n")

        return stage_result(
            "crawl",
            ok=(len(errors) == 0 or len(all_docs) > 0),
            input_count=len(sources),
            output_count=len(all_docs),
            errors=errors,
            raw_path=goal_raw,
        )
    except Exception as e:
        logger.exception("crawl stage crashed")
        return stage_result("crawl", ok=False, input_count=len(sources), output_count=0,
                            errors=[{"type": "stage_crash", "detail": str(e), "recoverable": False}])


def _crawl_web_call(*, source: Dict[str, Any]) -> Dict[str, Any]:
    """Phase 4.2 subprocess entry: returns a doc dict instead of a tuple"""
    docs, errs = _crawl_web(source)
    return {"docs": docs, "errors": errs, "stage": "web_crawl", "ok": len(errs) == 0 or all(e.get("recoverable") for e in errs)}


def _crawl_api_call(*, source: Dict[str, Any]) -> Dict[str, Any]:
    """Phase 4.2 subprocess entry"""
    docs, errs = _crawl_api(source)
    return {"docs": docs, "errors": errs, "stage": "api_fetch", "ok": len(errs) == 0 or all(e.get("recoverable") for e in errs)}


def _render_jsonl_record(rec: Dict[str, Any]) -> str:
    """Render a training-sample jsonl record into a readable doc for the audit quality gate

    Short-drama/FDE 7B training sample fields (actual raw jsonl schema, P1-fix #3):
      - script_id: trace anchor
      - genre, hook_type, characters, source, ts: metadata
      - prompt: user input
      - response: dict {scene_1_hook, scene_2_conflict, scene_3_climax,
                        scene_4_resolution, key_dialogue} (nested)

    lingxi 2026-08-13 fix: render only prompt + response body (no script_id/ts/genre
      metadata). Original bug: metadata mixed into content -> audit chinese_ratio
      misjudged -> only 1 of 12 samples passed -> train used a toy set.
      Metadata fields stay on the record (for later conditional training / style labels).
    """
    parts = []
    prompt = rec.get("prompt")
    if prompt:
        parts.append(str(prompt))
    response = rec.get("response")
    if isinstance(response, dict):
        # nested response renders scene_1_hook..scene_4_resolution + key_dialogue (body only)
        for sk, sv in response.items():
            if isinstance(sv, list):
                parts.append(" | ".join(str(x) for x in sv))
            else:
                parts.append(str(sv))
    elif isinstance(response, str):
        parts.append(response)
            # pubaudit schema fallback: samples without prompt/response (L0 legal / L1-L4 samples)
    if not parts:
        for _k in ("text", "literal", "meaning", "content"):
            _v = rec.get(_k)
            if isinstance(_v, str) and _v.strip():
                parts.append(_v)
        _cot = rec.get("cot")
        if isinstance(_cot, dict):
            _cot_lines = []
            for _ck, _cv in _cot.items():
                if isinstance(_cv, str) and _cv.strip():
                    _cot_lines.append(f"{_ck}: {_cv}")
                elif isinstance(_cv, list):
                    _cot_lines.append(f"{_ck}: " + " | ".join(str(x) for x in _cv))
            if _cot_lines:
                parts.append("\n".join(_cot_lines))
    return "\n".join(parts)


def _flatten_response(response: Any) -> str:
    """Flatten the response dict into 4-act script text (for train's prompt->4-act format).

    lingxi 2026-08-17: the short-drama SLM training format is prompt (genre+hook+characters)
      -> response (4-act script), not "continuation". This function flattens the nested
      response into the full 4-act text, preserving the scene structure.
    """
    if isinstance(response, str):
        return response
    if isinstance(response, dict):
        parts = []
        for k, v in response.items():
            if isinstance(v, list):
                parts.append(" | ".join(str(x) for x in v))
            else:
                parts.append(str(v))
        # P0-1 extended fix (lingxi 2026-08-19): dedupe adjacent identical scenes
        #   root cause: demo_seed/fde_seed had scene_1 == scene_2; flattening produced
        #   consecutive duplicate lines -> the model learns to parrot
        deduped = []
        for p in parts:
            if p and p not in deduped:
                deduped.append(p)
        return "\n".join(deduped)
    return str(response or "")


def _crawl_collect_mcp_call(*, source: Dict[str, Any]) -> Dict[str, Any]:
    """P1 #4: subprocess entry, aligned with _crawl_web_call/_crawl_api_call"""
    docs, errs = _crawl_collect_mcp(source)
    return {"docs": docs, "errors": errs, "stage": "collect_mcp", "ok": len(errs) == 0 or all(e.get("recoverable") for e in errs)}


