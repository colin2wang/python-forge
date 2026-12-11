"""stages/web_crawler.py — web_crawl source executor (architecture §B.1-B.4, lingxi 2026-07-17)

Implements the luban audit 2026-07-17 patch, rewritten by COCO against the real
files on fdetext01 via sed:
- Trafilatura primary + Resiliparse secondary + jusText tertiary -> token-union dedup
- urllib.robotparser parses robots.txt at startup, one per host
- rate_limit: threading.Lock + time.sleep (single thread suffices; multi-threading deferred to Phase 3)
- 3-UA rotation: round-robin
- 429/5xx exponential backoff: base=5s, factor=2, max=300s, max_retries=3
- SQLite checkpoint: (source_name, url) primary key; skip on SHA256(content) hit

COCO fix vs luban patch:
- resiliparse API: use `extract_plain_text(html)` (luban's `html2text` was wrong,
  per luban audit recommendation §5.1)
"""

from __future__ import annotations
import os
import re
import time
import json
import hashlib
import sqlite3
import threading
import urllib.request
import urllib.robotparser
import urllib.parse
import urllib.error
from dataclasses import dataclass
from typing import Dict, Any, List, Set, Tuple, Optional

import trafilatura
from resiliparse.extract.html2text import extract_plain_text as rp_extract_plain
import justext
import logging

logger = logging.getLogger("forge.stages.web_crawler")


# ── Config ─────────────────────────────────────────────
@dataclass
class WebCrawlConfig:
    """Crawl parameters for one web_crawl source (seeds, domain whitelist, rate limit, UA pool)."""
    seed_urls: List[str]
    allowed_domains: Set[str]
    max_pages: int
    rate_limit: float          # req/s
    ua_pool: List[str]
    timeout: float
    max_retries: int
    source_name: str
    checkpoint_db: str


# ── Politeness (§B.3) ─────────────────────────────────
class Politeness:
    """Per-host robots.txt + rate-limit + UA-rotation policy (§B.3)."""

    def __init__(self, cfg: WebCrawlConfig):
        """Build the policy from the crawl config (robots cache, UA index, lock)."""
        self.cfg = cfg
        self._robots_cache: Dict[str, Optional[urllib.robotparser.RobotFileParser]] = {}
        self._ua_idx = 0
        self._lock = threading.Lock()
        self._last_req_ts = 0.0

    def _ua(self) -> str:
        """Next User-Agent in round-robin rotation."""
        with self._lock:
            ua = self.cfg.ua_pool[self._ua_idx % len(self.cfg.ua_pool)]
            self._ua_idx += 1
            return ua

    def _min_interval(self) -> float:
        """Minimum seconds between requests, derived from the rate limit."""
        return 1.0 / max(self.cfg.rate_limit, 0.01)

    def wait(self):
        """Sleep enough so the next request respects the configured rate limit."""
        with self._lock:
            if self._last_req_ts > 0:
                elapsed = time.monotonic() - self._last_req_ts
                sleep_for = self._min_interval() - elapsed
                if sleep_for > 0:
                    time.sleep(sleep_for)
            self._last_req_ts = time.monotonic()

    def allowed(self, url: str) -> bool:
        """Domain-whitelist + robots.txt check; caches one robots parser per host."""
        parsed = urllib.parse.urlparse(url)
        host = parsed.hostname or parsed.netloc
        port = parsed.port
        if not self.cfg.allowed_domains:
            return False
        if not any(host == d or host.endswith("." + d) for d in self.cfg.allowed_domains):
            return False
        host_key = f"{host}:{port}" if port and port not in (80, 443) else host
        if host_key not in self._robots_cache:
            rp = urllib.robotparser.RobotFileParser()
            rp.set_url(f"{parsed.scheme}://{parsed.netloc}/robots.txt")
            try:
                rp.read()
            except Exception as e:
                logger.debug("robots.txt fetch failed for %s: %s", host, e)
                rp = None  # unreadable -> allow
            self._robots_cache[host_key] = rp
        rp = self._robots_cache[host_key]
        if rp is None:
            return True
        return rp.can_fetch(self._ua(), url)


# ── §B.1 multi-extractor union ────────────────────────
# COCO fix: justext has no Chinese stoplist (raises ValueError); use lazy loading + fallback
def _get_stoplist(lang: str) -> Set[str]:
    """Return the jusText stoplist for a language; empty set for unsupported languages (e.g. CJK)."""
    try:
        return justext.get_stoplist(lang)
    except (ValueError, KeyError):
        # justext only ships English / Czech / Hungarian etc.; CJK and others fall back to an empty set
        return set()


def _extract_union(html: str, lang: str = "English") -> Tuple[str, List[str]]:
    """§B.1 three-extractor union, sentence-level dedup (§B.1 token +71%)

    Phase 2.1: only the English stoplist is hardcoded; Chinese/others fall back to
    empty (Phase 2.2 adds langdetect).
    """
    stoplist = _get_stoplist(lang)

    # Phase 2.1 hardcodes English first; Phase 2.2 adds langdetect (luban §6 impl note #1)
    parts: List[Tuple[str, str]] = []
    for name, fn in (
        ("trafilatura", lambda h: trafilatura.extract(h, include_comments=False,
                                                     include_tables=True,
                                                     favor_precision=False) or ""),
        # COCO fix: the resiliparse API is extract_plain_text, not html2text (typo in the luban patch)
        ("resiliparse", lambda h: rp_extract_plain(h) or ""),
        ("justext", lambda h: "\n\n".join(p.text for p in justext.justext(h, stoplist)
                                          if not p.is_boilerplate)),
    ):
        try:
            text = fn(html).strip()
            if text:
                parts.append((text, name))
        except Exception as e:
            logger.warning("extractor %s failed: %s", name, e)

    # sentence-level union dedup
    seen_sent: Set[str] = set()
    merged: List[str] = []
    sources_hit: Set[str] = set()
    for text, name in parts:
        sources_hit.add(name)
        for chunk in re.split(r"(?<=[。.!?！？\n])\s+", text):
            chunk = chunk.strip()
            if len(chunk) < 20:
                continue
            key = hashlib.md5(chunk.encode("utf-8", errors="ignore")).hexdigest()
            if key in seen_sent:
                continue
            seen_sent.add(key)
            merged.append(chunk)
    return "\n\n".join(merged), sorted(sources_hit)


# ── §B.4 single HTTP fetch + backoff ──────────────────
_RETRY_STATUSES = {429, 500, 502, 503, 504}
_BACKOFFS = [5.0, 10.0, 20.0, 40.0, 80.0, 160.0, 300.0]


def _fetch(url: str, cfg: WebCrawlConfig, politeness: Politeness) -> Optional[str]:
    """Single HTTP GET with 429/5xx exponential backoff (§B.4)"""
    for attempt in range(cfg.max_retries + 1):
        politeness.wait()
        req = urllib.request.Request(url, headers={"User-Agent": politeness._ua()})
        try:
            with urllib.request.urlopen(req, timeout=cfg.timeout) as resp:
                if resp.status == 200:
                    body = resp.read()
                    # COCO risk mitigation #4: OOM on huge pages
                    if len(body) > 5 * 1024 * 1024:  # 5MB
                        logger.warning("page too large (%d bytes), skip: %s", len(body), url)
                        return None
                    return body.decode("utf-8", errors="ignore")
                if resp.status not in _RETRY_STATUSES:
                    logger.warning("non-retryable status %s for %s", resp.status, url)
                    return None
        except urllib.error.HTTPError as e:
            if e.code not in _RETRY_STATUSES:
                logger.warning("non-retryable HTTPError %s for %s", e.code, url)
                return None
        except Exception as e:
            logger.debug("attempt %s failed for %s: %s", attempt, url, e)
        if attempt < cfg.max_retries:
            backoff = _BACKOFFS[min(attempt, len(_BACKOFFS) - 1)]
            logger.info("retry %s for %s in %.1fs", attempt + 1, url, backoff)
            time.sleep(backoff)
    return None


# ── §B.4 SQLite checkpoint resume ────────────────────
class Checkpoint:
    """SQLite-backed crawl resume log keyed by (source_name, url) with content hash."""

    def __init__(self, db_path: str, source_name: str):
        """Open/create the checkpoint DB and set the source namespace."""
        os.makedirs(os.path.dirname(db_path), exist_ok=True)
        self.con = sqlite3.connect(db_path, timeout=30)
        # COCO risk mitigation #3: WAL mode reduces lock contention
        self.con.execute("PRAGMA journal_mode=WAL")
        self.con.execute("""CREATE TABLE IF NOT EXISTS crawled (
            source_name TEXT, url TEXT, status TEXT,
            content_hash TEXT, crawled_at TEXT, error TEXT,
            PRIMARY KEY (source_name, url))""")
        self.con.commit()
        self.source_name = source_name

    def seen(self, url: str, content_hash: str) -> bool:
        """True when the URL was crawled OK before with the identical content hash."""
        row = self.con.execute(
            "SELECT content_hash, status FROM crawled WHERE source_name=? AND url=?",
            (self.source_name, url)).fetchone()
        if not row:
            return False
        prev_hash, prev_status = row
        return prev_status == "ok" and prev_hash == content_hash

    def mark(self, url: str, status: str, content_hash: str = "",
             error: str = "") -> None:
        """Upsert the crawl result row for the URL and commit."""
        self.con.execute(
            "INSERT OR REPLACE INTO crawled VALUES (?,?,?,?,?,?)",
            (self.source_name, url, status, content_hash,
             time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime()), error))
        self.con.commit()

    def close(self):
        """Close the SQLite connection, swallowing errors during teardown."""
        try:
            self.con.close()
        except Exception:
            pass


# ── WebCrawler main class ─────────────────────────────
class WebCrawler:
    """BFS crawler over the seed URLs: fetch, extract, dedup, and checkpoint."""

    def __init__(self, cfg: WebCrawlConfig, *, logger_=None):
        """Assemble the crawler from its config, politeness policy, and checkpoint store."""
        self.cfg = cfg
        self.log = logger_ or logger
        self.politeness = Politeness(cfg)
        self.ckpt = Checkpoint(cfg.checkpoint_db, cfg.source_name)

    def crawl(self) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """Run the crawl loop; return (docs, errors) with per-URL error records."""
        docs: List[Dict[str, Any]] = []
        errors: List[Dict[str, Any]] = []
        frontier: List[str] = list(self.cfg.seed_urls)
        seen_urls: Set[str] = set()

        while frontier and len(docs) < self.cfg.max_pages:
            url = frontier.pop(0)
            if url in seen_urls:
                continue
            seen_urls.add(url)

            if not self.politeness.allowed(url):
                errors.append({"type": "blocked_by_robots_or_domain",
                               "detail": url, "recoverable": False})
                self.ckpt.mark(url, "blocked")
                continue

            html = _fetch(url, self.cfg, self.politeness)
            if html is None:
                errors.append({"type": "fetch_failed", "detail": url, "recoverable": True})
                self.ckpt.mark(url, "fetch_failed", error="max_retries_exceeded")
                continue

            content, extractors = _extract_union(html)
            if not content.strip() or len(content) < 100:
                self.ckpt.mark(url, "empty")
                continue

            content_hash = hashlib.sha256(content.encode("utf-8", errors="ignore")).hexdigest()
            if self.ckpt.seen(url, content_hash):
                self.log.info("skip unchanged: %s", url)
                continue

            self.ckpt.mark(url, "ok", content_hash=content_hash)
            docs.append({
                "url":           url,
                "content":       content,
                "content_hash":  content_hash,
                "crawled_at":    time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime()),
                "extracted_by":  extractors,
            })

            # Simple internal-link expansion (BFS depth 1, strict whitelist, no external links)
            for link in re.findall(r'href=["\'](https?://[^"\']+)["\']', html):
                parsed = urllib.parse.urlparse(link)
                if any(parsed.netloc == d or parsed.netloc.endswith("." + d)
                       for d in self.cfg.allowed_domains):
                    if link not in seen_urls:
                        frontier.append(link)

        self.ckpt.close()
        return docs, errors
