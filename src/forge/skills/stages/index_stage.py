"""stages/index_stage.py — Stage 5: indexing (writes SQLite, shared by training + senses/data.py)

§H integration contract: the training_index table is the single data source for senses/data.py.
Table fields (Phase 1):
  doc_id, source_goal_id, source_name, source_type, source_path,
  content, content_length,
  hash, normalized_hash,
  quality_score, quality_band,
  stage,         -- current stage marker (this stage writes 'indexed')
  created_at,    -- write time (senses/data.py uses this for 24h-new queries)

§F.4 copyright_hold defaults to false (Phase 2 adds the copyright gate).
"""

from __future__ import annotations
import json
import logging
import os
import sqlite3
from contextlib import contextmanager
from typing import Any, Dict, List

from ._common import stage_result, CLEAN_DIR, INDEX_DIR, PIPELINE_ROOT, DB_PATH, now_iso

logger = logging.getLogger("forge.stages.index")

SCHEMA = """
CREATE TABLE IF NOT EXISTS training_index (
    doc_id              TEXT PRIMARY KEY,
    source_goal_id      TEXT NOT NULL,
    source_name         TEXT NOT NULL,
    source_type         TEXT,
    source_path         TEXT,
    content             TEXT NOT NULL,
    content_length      INTEGER,
    normalized_hash     TEXT NOT NULL,    -- luban audit P1 fix (d): unique key, replaces the old hash field
    quality_score       REAL,
    quality_band        TEXT,
    copyright_hold      INTEGER DEFAULT 0,
    stage               TEXT DEFAULT 'indexed',
    created_at          TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_goal_hash  ON training_index(source_goal_id, normalized_hash);
CREATE INDEX IF NOT EXISTS idx_created_at ON training_index(created_at);
CREATE INDEX IF NOT EXISTS idx_goal_band  ON training_index(source_goal_id, quality_band);
"""


@contextmanager
def _connect():
    """Open a SQLite connection with the schema ensured; commit+close on exit."""
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.executescript(SCHEMA)
    try:
        yield conn
    finally:
        conn.commit()
        conn.close()


def _ensure_schema():
    """§H.1: ensure the table exists when index_stage starts"""
    with _connect() as conn:
        pass


def run(goal_id: str) -> Dict[str, Any]:
    """Stage 5 entry: insert cleaned docs into the training_index SQLite table.

    Reads CLEAN_DIR/<goal_id>.jsonl. Doc identity is
    <goal_id>::<source_name>::<doc_id|hash>; existing rows are skipped
    (incremental), missing normalized_hash marks the doc as skipped.
    """
    try:
        _ensure_schema()

        in_path = os.path.join(CLEAN_DIR, f"{goal_id}.jsonl")
        if not os.path.isfile(in_path):
            return stage_result("index", ok=False, input_count=0, output_count=0,
                                errors=[{"type": "clean_not_found", "detail": in_path, "recoverable": False}])

        docs: List[Dict[str, Any]] = []
        with open(in_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                docs.append(json.loads(line))

        # normalized_hash is the unique key; content serves as the doc_id suffix
        # when the same doc appears under multiple goals: doc_id = <goal_id>::<source_path>::<hash>
        inserted = 0
        skipped = 0
        now = now_iso()
        with _connect() as conn:
            cur = conn.cursor()
            for d in docs:
                hash_ = d.get("normalized_hash")
                if not hash_:
                    skipped += 1
                    continue
                doc_id = f"{goal_id}::{d.get('source_name', 'unknown')}::{d.get('doc_id', hash_)}"
                # §F.3 incremental: skip if already present
                cur.execute("SELECT 1 FROM training_index WHERE doc_id = ?", (doc_id,))
                if cur.fetchone() is not None:
                    skipped += 1
                    continue
                cur.execute("""
                    INSERT OR REPLACE INTO training_index (
                        doc_id, source_goal_id, source_name, source_type, source_path,
                        content, content_length, normalized_hash,
                        quality_score, quality_band, copyright_hold, stage, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    doc_id,
                    goal_id,
                    d.get("source_name", "unknown"),
                    d.get("source_type"),
                    d.get("source_path"),
                    d.get("content", ""),
                    len(d.get("content", "")),
                    hash_,
                    d.get("quality_score"),
                    d.get("quality_band"),
                    0,  # copyright_hold defaults to false (Phase 2 wires the gate)
                    "indexed",
                    now,
                ))
                inserted += 1

        total_in_db = 0
        with _connect() as conn:
            cur = conn.cursor()
            cur.execute("SELECT COUNT(*) FROM training_index WHERE source_goal_id = ?", (goal_id,))
            total_in_db = cur.fetchone()[0]

        return stage_result(
            "index",
            ok=True,
            input_count=len(docs),
            output_count=inserted,
            inserted_count=inserted,
            skipped_count=skipped,
            indexed_count=inserted,
            total_in_db=total_in_db,
            db_path=DB_PATH,
        )
    except Exception as e:
        logger.exception("index stage crashed")
        return stage_result("index", ok=False, input_count=0, output_count=0,
                            errors=[{"type": "stage_crash", "detail": str(e), "recoverable": False}])


def get_training_corpus(goal_id: str, *, min_quality: float = 0.3) -> List[Dict[str, Any]]:
    """Training corpus loader for skills/train.py (wired in Phase 2)"""
    with _connect() as conn:
        cur = conn.cursor()
        cur.execute("""
            SELECT doc_id, content, quality_score FROM training_index
            WHERE source_goal_id = ?
              AND copyright_hold = 0
              AND quality_score >= ?
              AND stage = 'indexed'
            ORDER BY quality_score DESC
        """, (goal_id, min_quality))
        return [{"doc_id": r[0], "content": r[1], "quality_score": r[2]} for r in cur.fetchall()]
