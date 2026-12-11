"""skills/_augment_eda.py — Forge data augmentation (EDA) script

Accepts cleaned jsonl, outputs augmented jsonl (after dedup).
Performs the following transformations:
  1. Sentence shuffle: reorder sentences within paragraph (paragraph level)
  2. Span swap: random swap two sentences within paragraph (preserving order statistics)
  3. Sentence truncation: take first N sentences for trimmed variants (1/2, 2/3, 3/4)
  4. Closing variations: extract last sentence for shortened variants

No LLM calls, no network. Pure local transform. Fast + safe.

Usage:
    python3 -m skills._augment_eda \
        --input /home/bwang/.forge/data/training/cleaned/writer_mabo_wangxo_v1.jsonl \
        --output /home/bwang/.forge/data/training/augmented/writer_mabo_wangxo_v1_aug.jsonl \
        --factor 10

factor=10: 67 docs * 10 = 670 docs (including originals).
"""
from __future__ import annotations
import os, sys, json, re, random, argparse, hashlib
from typing import List, Dict, Any

_ZH_SENT_END = re.compile(r'(?<=[。！？])|(?<=[。！？])"')

def split_sentences(text: str) -> List[str]:
    """Split mixed Chinese/English text by 。！？ (preserve delimiters)"""
    parts = _ZH_SENT_END.split(text)
    return [p.strip() for p in parts if p.strip()]


def transform_shuffle(doc: Dict[str, Any], seed: int) -> Dict[str, Any]:
    """Shuffle sentences within paragraph (preserve overall paragraph order)"""
    rng = random.Random(seed)
    text = doc.get("content", "")
    sents = split_sentences(text)
    if len(sents) < 4:
        return doc
    middle = sents[1:-1]
    rng.shuffle(middle)
    out = "".join([sents[0]] + middle + [sents[-1]])
    d = dict(doc); d["content"] = out
    d["aug_method"] = "shuffle"; d["aug_seed"] = seed
    return d


def transform_swap(doc: Dict[str, Any], seed: int) -> Dict[str, Any]:
    """Adjacent pairwise swap (50% pairs swap)"""
    rng = random.Random(seed + 1)
    text = doc.get("content", "")
    sents = split_sentences(text)
    if len(sents) < 4:
        return doc
    for i in range(0, len(sents) - 1, 2):
        if rng.random() < 0.5:
            sents[i], sents[i+1] = sents[i+1], sents[i]
    out = "".join(sents)
    d = dict(doc); d["content"] = out
    d["aug_method"] = "swap"; d["aug_seed"] = seed
    return d


def transform_truncate(doc: Dict[str, Any], seed: int, ratio: float = 0.7) -> Dict[str, Any]:
    """Truncate tail of paragraph by ratio"""
    text = doc.get("content", "")
    if len(text) < 200:
        return doc
    cut = int(len(text) * ratio)
    out = text[:cut]
    d = dict(doc); d["content"] = out
    d["aug_method"] = f"truncate_{ratio}"; d["aug_seed"] = seed
    return d


def transform_segment(doc: Dict[str, Any], seed: int, start_ratio: float = 0.0, end_ratio: float = 0.6) -> Dict[str, Any]:
    """Slice a middle segment"""
    text = doc.get("content", "")
    if len(text) < 500:
        return doc
    start = int(len(text) * start_ratio)
    end = int(len(text) * end_ratio)
    out = text[start:end]
    d = dict(doc); d["content"] = out
    d["aug_method"] = f"slice_{start_ratio}_{end_ratio}"; d["aug_seed"] = seed
    return d


# Main augment matrix: (transforms applied to original)
AUG_PLAN = [
    ("shuffle", transform_shuffle, {}),
    ("swap", transform_swap, {}),
    ("trunc07", lambda d, s: transform_truncate(d, s, 0.7), {}),
    ("trunc05", lambda d, s: transform_truncate(d, s, 0.5), {}),
    ("slice_b", lambda d, s: transform_segment(d, s, 0.1, 0.8), {}),
    ("slice_m", lambda d, s: transform_segment(d, s, 0.2, 0.7), {}),
]


def augment_one(doc: Dict[str, Any], seed: int) -> List[Dict[str, Any]]:
    """Return [original, aug1, aug2, ...] for one original doc"""
    out = [doc]  # original always first
    for i, (label, fn, kwargs) in enumerate(AUG_PLAN):
        try:
            aug = fn(doc, seed + i, **kwargs)
            if aug and aug.get("content"):
                out.append(aug)
        except Exception:
            pass
    return out


def main():
    """CLI entry: read cleaned jsonl, write augmented jsonl."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--factor", type=int, default=10, help="number of augmented variants per original doc (including original)")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    docs = []
    with open(args.input, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line: continue
            try: docs.append(json.loads(line))
            except: pass

    print(f"[augment_eda] input={args.input} {len(docs)} docs")

    out_docs = []
    seen_hashes = set()
    for i, doc in enumerate(docs):
        seed = hash(doc.get("content", "")) & 0xffff
        augmented = augment_one(doc, seed)
        for a in augmented:
            content = a.get("content", "")
            if not content: continue
            h = hashlib.md5(content.encode("utf-8")).hexdigest()
            if h in seen_hashes: continue
            seen_hashes.add(h)
            # Modify doc_id to keep unique
            a["doc_id"] = f"{a.get('doc_id','x')}::{a.get('aug_method','orig')}"
            a.setdefault("source_goal_id", "writer_mabo_wangxo_v1")
            out_docs.append(a)

    print(f"[augment_eda] out_docs={len(out_docs)} (after dedup)")

    with open(args.output, "w", encoding="utf-8") as f:
        for d in out_docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    print(f"[augment_eda] wrote {args.output}")


if __name__ == "__main__":
    main()