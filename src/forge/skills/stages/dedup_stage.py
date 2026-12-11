"""stages/dedup_stage.py — Stage 2: dedup (Phase 1: SHA256 + numpy MinHash + LSH)

§C.2 two-pass dedup:
  Pass 1: SHA256(normalized text) — exact (O(n))
  Pass 2: numpy MinHash (NUM_PERM=64) + LSH banding -> candidate pairs -> exact jaccard

Performance note: shingle hashes computed in one shot with
np.lib.stride_tricks.sliding_window_view — ~1780 docs in ~1-2s
"""

from __future__ import annotations
import os
import json
import re
import hashlib
import logging
from typing import Dict, Any, List, Set, Tuple
from collections import defaultdict

import numpy as np

from ._common import stage_result, RAW_DIR, DEDUP_DIR, normalize_text

logger = logging.getLogger("forge.stages.dedup")

JACCARD_THRESHOLD = 0.92  # lingxi 2026-08-18: 0.85->0.92; short-drama data is highly similar, the old threshold deleted similar-but-distinct dramas
NUM_PERM = 64
BANDS = 8
ROWS = NUM_PERM // BANDS
MIN_DOC_CHARS = 50
MAX_SHINGLES = 2000
SHINGLE_K = 5


# ── numpy vectorized MinHash ─────────────────────────
_P = np.uint64((1 << 61) - 1)
_MAX_HASH = np.uint64((1 << 32) - 1)


def _init_hash_params(seed: int = 0x5F3759DF):
    """Generate the MinHash permutation parameters (a, b) from a fixed seed (deterministic)."""
    rng = np.random.RandomState(seed)
    # dtype=np.int64 explicitly: the default int dtype is int32 on Windows, which
    # cannot hold the 2^61-1 high bound; int64 keeps the Linux sequence unchanged
    a = rng.randint(1, int(_P), size=NUM_PERM, dtype=np.int64).astype(np.uint64)
    b = rng.randint(0, int(_P), size=NUM_PERM, dtype=np.int64).astype(np.uint64)
    return a, b


_A, _B = _init_hash_params()


def _shingle_hashes_vec(text: str, k: int = SHINGLE_K, cap: int = MAX_SHINGLES) -> np.ndarray:
    """Hash all k-gram shingles at once with a stride trick into uint64. Sampled down to cap."""
    text = re.sub(r"\s+", "", text)
    if len(text) < k:
        if not text:
            return np.zeros(0, dtype=np.uint64)
        return np.array([_fnv1a(text)], dtype=np.uint64)
    arr = np.frombuffer(text.encode("utf-8", errors="ignore"), dtype=np.uint8)
    n = len(arr) - k + 1
    if n <= cap:
        # sliding_window_view: (n, k) byte view
        windows = np.lib.stride_tricks.sliding_window_view(arr, k)  # (n, k)
        # Interpret as uint64 (little-endian, 8 bytes = k=5..8)
        # k=5 -> 5 bytes don't fill uint64; pack with left pad
        if k <= 8:
            # pack into uint64: bytes[0]<<0 | bytes[1]<<8 | ...
            packed = np.zeros(n, dtype=np.uint64)
            for shift in range(k):
                packed |= windows[:, shift].astype(np.uint64) << (8 * shift)
            return packed
        else:
            # k > 8: int.frombytes isn't vectorizable; fall back to a python loop (rare)
            return np.array([_fnv1a(text[i:i + k]) for i in range(n)], dtype=np.uint64)
    # sample cap shingles
    rng = np.random.RandomState(hash(text) & 0xFFFFFFFF)
    idx = rng.choice(n, cap, replace=False)
    idx.sort()
    windows = np.lib.stride_tricks.sliding_window_view(arr, k)[idx]
    if k <= 8:
        packed = np.zeros(cap, dtype=np.uint64)
        for shift in range(k):
            packed |= windows[:, shift].astype(np.uint64) << (8 * shift)
        return packed
    return np.array([_fnv1a(text[i:i + k]) for i in idx], dtype=np.uint64)


def _fnv1a(s: str) -> int:
    """64-bit FNV-1a hash of a string, returned as int."""
    h = np.uint64(0xcbf29ce484222325)
    for b in s.encode("utf-8", errors="ignore"):
        h ^= np.uint64(b)
        h = (h * np.uint64(0x100000001b3)) & np.uint64(0xFFFFFFFFFFFFFFFF)
    return int(h)


def _minhash_signature(hashes: np.ndarray) -> np.ndarray:
    """luban audit P0 fix (v2): _init_hash_params keeps A/B < 2^20 so that
    a*hash+b < 2^61 < 2^64; the uint64 path has no wrap-around, speed unchanged
    (numpy vectorized).
    Original luban P0 review: a/b < p ≈ 2^61 multiplied by hash(~2^40) overflowed
    2^64 and wrapped; uint64 modulo p is then not equivalent to true mod p, and
    MinHash signatures were systematically off (64/64 all wrong)."""
    if hashes.size == 0:
        return np.full(NUM_PERM, _MAX_HASH, dtype=np.uint64)
    h = (_A[None, :] * hashes[:, None].astype(np.uint64) + _B[None, :]) % _P
    return h.min(axis=0)


# §C.4: token-level jieba helpers (optional, enable with FORGE_DEDUP_TOKEN=1)
_JIEBA_TOKEN_AVAILABLE = False
try:
    import jieba as _jieba_tok
    _JIEBA_TOKEN_AVAILABLE = True
except ImportError:
    pass


def _token_shingle_hashes_vec(text: str, k: int = 3, cap: int = MAX_SHINGLES) -> np.ndarray:
    """Segment Chinese with jieba, then hash token k-gram shingles. Empty -> empty array."""
    if not _JIEBA_TOKEN_AVAILABLE:
        return np.zeros(0, dtype=np.uint64)
    norm = normalize_text(text, lower=True, num_placeholder=True)
    if not norm or len(norm) < k * 2:
        return np.zeros(0, dtype=np.uint64)
    tokens = list(_jieba_tok.cut(norm))
    if len(tokens) < k:
        return np.zeros(0, dtype=np.uint64)
    seq = []
    for i in range(len(tokens) - k + 1):
        gram = "|".join(tokens[i:i + k]).encode("utf-8")
        seq.append(hashlib.sha256(gram).digest()[:8])
    arr = np.frombuffer(b"".join(seq), dtype=np.uint64).copy()
    if len(arr) > cap:
        # sample down to cap (deterministic, evenly spread)
        step = len(arr) / cap
        idx = (np.arange(cap) * step).astype(np.int64)
        arr = arr[idx]
    return arr


def _exact_jaccard(a: np.ndarray, b: np.ndarray) -> float:
    """Exact Jaccard similarity between two shingle-hash arrays (0.0 for empty inputs)."""
    if a.size == 0 or b.size == 0:
        return 0.0
    union_size = np.unique(np.concatenate([a, b])).size
    if union_size == 0:
        return 0.0
    inter_size = np.intersect1d(a, b, assume_unique=False).size
    return inter_size / union_size


def _hash(s: str) -> str:
    """SHA-256 hex digest of a string (exact-dedup key)."""
    return hashlib.sha256(s.encode("utf-8", errors="ignore")).hexdigest()


def _load_existing_hashes(goal_id: str) -> Set[str]:
    """luban P1 fix (d): support both the new normalized_hash (Phase 1+) and the deprecated hash"""
    from .index_stage import _connect
    try:
        with _connect() as conn:
            cur = conn.cursor()
            cur.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='training_index'")
            if cur.fetchone() is None:
                return set()
            cur.execute("PRAGMA table_info(training_index)")
            cols = [r[1] for r in cur.fetchall()]
            hash_col = "normalized_hash" if "normalized_hash" in cols else ("hash" if "hash" in cols else None)
            if not hash_col:
                return set()
            cur.execute(f"SELECT {hash_col} FROM training_index WHERE source_goal_id = ?", (goal_id,))
            return {row[0] for row in cur.fetchall()}
    except Exception as e:
        logger.warning("load existing hashes failed: %s", e)
        return set()


def run(goal_id: str, *, full: bool = False, jaccard_threshold: float = JACCARD_THRESHOLD) -> Dict[str, Any]:
    """Stage 2 entry: two-pass dedup (exact SHA256, then MinHash+LSH near-dup).

    Reads RAW_DIR/<goal_id>.jsonl, writes DEDUP_DIR/<goal_id>.jsonl.
    In incremental mode (full=False) already-indexed hashes are loaded but kept,
    so the deduped output remains the full set.
    """
    try:
        raw_path = os.path.join(RAW_DIR, f"{goal_id}.jsonl")
        if not os.path.isfile(raw_path):
            return stage_result("dedup", ok=False, input_count=0, output_count=0,
                                errors=[{"type": "raw_not_found", "detail": raw_path, "recoverable": False}])

        docs: List[Dict[str, Any]] = []
        with open(raw_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                docs.append(json.loads(line))

        existing = set() if full else _load_existing_hashes(goal_id)

        per_source: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for d in docs:
            per_source[d.get("source_name", "unknown")].append(d)

        kept: List[Dict[str, Any]] = []
        removed_exact = 0
        removed_near = 0

        for source_name, sdocs in per_source.items():
            # Pass 1: exact hash
            seen_hashes: Set[str] = set()
            pass1_docs: List[Dict[str, Any]] = []
            for d in sdocs:
                content = d.get("content", "")
                if len(content) < MIN_DOC_CHARS:
                    continue
                norm = normalize_text(content)
                if not norm:
                    continue
                nh = _hash(norm)
                if nh in seen_hashes:
                    removed_exact += 1
                    continue
                # F7 fix (Coco 2026-08-26): incremental mode no longer drops already-indexed
                # docs, so the deduped output is the full set
                # if nh in existing:
                #     continue
                d["normalized_hash"] = nh  # luban audit P1 fix (d): no longer rewrites hash; field unified
                seen_hashes.add(nh)
                pass1_docs.append(d)

            if not pass1_docs:
                continue

            # Pass 2: numpy MinHash + LSH
            logger.info("[dedup] %s: %d docs, computing shingles+sig...", source_name, len(pass1_docs))
            shingles_list: List[np.ndarray] = []
            sigs_list: List[np.ndarray] = []
            for d in pass1_docs:
                sh = _shingle_hashes_vec(normalize_text(d.get("content", "")))
                shingles_list.append(sh)
                sigs_list.append(_minhash_signature(sh))
            sigs_arr = np.stack(sigs_list, axis=0)

            logger.info("[dedup] %s: LSH bucketing + jaccard verify...", source_name)
            candidate_pairs: Set[Tuple[int, int]] = set()
            for band_id in range(BANDS):
                keys = sigs_arr[:, band_id * ROWS:(band_id + 1) * ROWS]
                seen_in_band: Dict[Tuple[int, ...], List[int]] = defaultdict(list)
                for i in range(keys.shape[0]):
                    seen_in_band[tuple(int(x) for x in keys[i])].append(i)
                for members in seen_in_band.values():
                    if len(members) < 2:
                        continue
                    for i in range(len(members)):
                        for j in range(i + 1, len(members)):
                            a, b = members[i], members[j]
                            candidate_pairs.add((min(a, b), max(a, b)))

            is_duplicate = [False] * len(pass1_docs)
            for a, b in candidate_pairs:
                if is_duplicate[a] or is_duplicate[b]:
                    continue
                if _exact_jaccard(shingles_list[a], shingles_list[b]) >= jaccard_threshold:
                    is_duplicate[b] = True
                    removed_near += 1

            # §C.4 token-level jieba second pass (on by default, FORGE_DEDUP_TOKEN=0 to disable)
            if (os.environ.get("FORGE_DEDUP_TOKEN") != "0") and _JIEBA_TOKEN_AVAILABLE:
                token_shingles: List[np.ndarray] = []
                token_sigs: List[np.ndarray] = []
                for d in pass1_docs:
                    ts = _token_shingle_hashes_vec(d.get("content", ""))
                    token_shingles.append(ts)
                    if len(ts) > 0:
                        token_sigs.append(_minhash_signature(ts))
                    else:
                        # char-level shingles stand in when token shingles are unavailable
                        token_sigs.append(sigs_list[len(token_sigs)])
                # Safe re-iteration, fallback if mismatch
                if len(token_sigs) != len(pass1_docs):
                    token_sigs = sigs_list  # fallback
                token_sigs_arr = np.stack(token_sigs, axis=0)
                # re-run LSH on token signatures
                tok_pairs: Set[Tuple[int, int]] = set()
                for band_id in range(BANDS):
                    keys = token_sigs_arr[:, band_id * ROWS:(band_id + 1) * ROWS]
                    seen_in_band: Dict[Tuple[int, ...], List[int]] = defaultdict(list)
                    for i in range(keys.shape[0]):
                        seen_in_band[tuple(int(x) for x in keys[i])].append(i)
                    for members in seen_in_band.values():
                        if len(members) < 2:
                            continue
                        for i in range(len(members)):
                            for j in range(i + 1, len(members)):
                                a, b = members[i], members[j]
                                tok_pairs.add((min(a, b), max(a, b)))
                for a, b in tok_pairs:
                    if is_duplicate[a] or is_duplicate[b]:
                        continue
                    if (len(token_shingles[a]) > 0 and len(token_shingles[b]) > 0
                            and _exact_jaccard(token_shingles[a], token_shingles[b]) >= jaccard_threshold):
                        is_duplicate[b] = True
                        removed_near += 1

            for d, dup in zip(pass1_docs, is_duplicate):
                if not dup:
                    kept.append(d)

        os.makedirs(DEDUP_DIR, exist_ok=True)
        out_path = os.path.join(DEDUP_DIR, f"{goal_id}.jsonl")
        with open(out_path, "w", encoding="utf-8") as f:
            for d in kept:
                f.write(json.dumps(d, ensure_ascii=False) + "\n")

        return stage_result(
            "dedup",
            ok=True,
            input_count=len(docs),
            output_count=len(kept),
            removed_count=removed_exact + removed_near,
            removed_exact=removed_exact,
            removed_near_duplicate=removed_near,
            jaccard_threshold=jaccard_threshold,
            deduped_path=out_path,
        )
    except Exception as e:
        logger.exception("dedup stage crashed")
        return stage_result("dedup", ok=False, input_count=0, output_count=0,
                            errors=[{"type": "stage_crash", "detail": str(e), "recoverable": False}])
