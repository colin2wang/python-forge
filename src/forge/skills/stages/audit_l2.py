"""stages/audit_l2.py — Stage 3 Layer 2: fastText bootstrapped classifier (Phase 2.2)

§D.2 L2 bootstrapped training (no GPU / no human labels):
  1. Use L1 heuristics to assign 3-class labels to a batch of training samples
     - literature: Chinese density > 0.4
     - dialogue:   >= 5 quotes + >= 2 dialogue keywords
     - noise:      code / lists / non-Chinese
  2. Train fasttext.supervised for 5 epochs (~1-2 seconds)
  3. Use the trained model to predict 3-class probabilities for the remaining docs
  4. Take P(literature) as l2_score; audit_stage combines them as (1-w)*L1 + w*L2

§F.5 risk mitigation:
  - Training data must be >= 30 samples to be meaningful; < 30 skips L2 entirely
    (falls back to L1 only)
  - Model is written to ~/.forge/data/models/l2_classifier.bin
"""

from __future__ import annotations
import os
import re
import json
import tempfile
import logging
from typing import Dict, Any, List, Tuple

logger = logging.getLogger("forge.stages.audit_l2")

L2_MODEL_PATH = os.path.expanduser("~/.forge/data/models/l2_classifier.bin")
L2_TRAIN_MIN_SAMPLES = 30
L2_DEFAULT_WEIGHT = 0.4  # final = 0.6 * L1 + 0.4 * L2

_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
# Chinese/English quotes + corner brackets + book-title marks, unified into one char class
_QUOTE_RE = re.compile("[\u300c\u300d\u300e\u300f\u201c\u201d\u2018\u2019\u300a\u300b\"\u0027]")
# Functional keyword patterns against Chinese dialogue markers — keep Chinese as data
_DIALOGUE_KW_RE = re.compile(r"(我[说问]|他[说问]|她[说问]|你[说问]|说道|答道|问道|喊道)")
_CODE_KW_RE = re.compile(r"\b(def|class|import|return|if|else|for|while)\b")
_LIST_LINE_RE = re.compile(r"^\s*(\d+[.)]|[-*+])\s+")


def _chinese_ratio(t: str) -> float:
    """Ratio of CJK characters in the text; 0.0 for empty input."""
    if not t:
        return 0.0
    return len(_CJK_RE.findall(t)) / max(len(t), 1)


def _label_self(text: str) -> str:
    """Bootstrap label: 3 classes (heuristic, seeds fasttext supervised training)"""
    n = len(text)
    if n < 50:
        return "noise"
    cjk = _chinese_ratio(text)
    quote_chars = len(_QUOTE_RE.findall(text))
    kw_hits = len(_DIALOGUE_KW_RE.findall(text))

    # dialogue: >= 5 quotes + >= 2 dialogue keywords
    if quote_chars >= 5 and kw_hits >= 2:
        return "dialogue"
    # noise: code blocks
    if len(_CODE_KW_RE.findall(text)) >= 3:
        return "noise"
    # noise: lists (>= 50% of lines are list items)
    lines = text.splitlines()
    if len(lines) >= 5:
        list_lines = sum(1 for l in lines if _LIST_LINE_RE.match(l))
        if list_lines / len(lines) >= 0.5:
            return "noise"
    # literature: high Chinese density
    if cjk >= 0.4:
        return "literature"
    return "noise"


def _tokenize_for_fasttext(text: str) -> str:
    """Chinese per char, English per word — fasttext subwords need space tokenization"""
    text = re.sub(r"\s+", " ", text.replace("\n", " ").replace("\r", " ")).strip()
    text = text[:2000]
    out = []
    for c in text:
        if 0x4e00 <= ord(c) <= 0x9fff:
            out.append(" ")
            out.append(c)
            out.append(" ")
        else:
            out.append(c)
    s = "".join(out)
    return re.sub(r"\s+", " ", s).strip()


def _write_train_file(docs: List[Dict[str, Any]], path: str) -> int:
    """Write fasttext-format lines (__label__<label> <tokenized>); return the sample count."""
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for d in docs:
            text = d.get("content") or ""
            if not text:
                continue
            label = _label_self(text)
            tokenized = _tokenize_for_fasttext(text)
            if tokenized:
                f.write(f"__label__{label} {tokenized}\n")
                n += 1
    return n


def _train_or_skip(train_path: str, model_path: str) -> Tuple[Any, bool]:
    """Train the fasttext supervised model and save it; (None, False) if fasttext is unavailable or training fails."""
    try:
        import fasttext
    except ImportError:
        logger.warning("fasttext not available, skip L2")
        return None, False
    try:
        model = fasttext.train_supervised(
            train_path,
            epoch=5,
            lr=0.5,
            wordNgrams=2,
            dim=50,
            minn=2,
            maxn=5,
            loss="softmax",
            verbose=False,
        )
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        model.save_model(model_path)
        return model, True
    except Exception as e:
        logger.warning("fasttext training failed: %s", e)
        return None, False


def _l2_predict(model: Any, text: str) -> Dict[str, float]:
    """Predict 3-class probabilities {literature, dialogue, noise} for one text."""
    cleaned = _tokenize_for_fasttext(text)
    if not cleaned:
        return {"literature": 0.0, "dialogue": 0.0, "noise": 1.0}
    labels, probs = model.predict(cleaned, k=3)
    return {l.replace("__label__", ""): p for l, p in zip(labels, probs)}


def train_from_docs(docs: List[Dict[str, Any]], *, model_path: str = L2_MODEL_PATH) -> Dict[str, Any]:
    """Bootstrap-train the L2 classifier from docs; returns {ok, n_train, model_path|reason}."""
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as tf:
        train_path = tf.name
    try:
        n = _write_train_file(docs, train_path)
        if n < L2_TRAIN_MIN_SAMPLES:
            return {"ok": False, "n_train": n, "reason": f"need >= {L2_TRAIN_MIN_SAMPLES} samples"}
        model, ok = _train_or_skip(train_path, model_path)
        if not ok:
            return {"ok": False, "n_train": n, "reason": "train_failed"}
        return {"ok": True, "n_train": n, "model_path": model_path}
    finally:
        try:
            os.unlink(train_path)
        except OSError:
            pass


def load_model(model_path: str = L2_MODEL_PATH) -> Any:
    """Load the fasttext model from disk; None if missing or unloadable."""
    if not os.path.isfile(model_path):
        return None
    try:
        import fasttext
        return fasttext.load_model(model_path)
    except Exception as e:
        logger.warning("fasttext load_model failed: %s", e)
        return None


def apply_l2(docs: List[Dict[str, Any]], *, weight: float = L2_DEFAULT_WEIGHT,
             model_path: str = L2_MODEL_PATH) -> Dict[str, Any]:
    """Add l2_score + l2_label to docs (does not modify quality_score; audit_stage combines them)"""
    model = load_model(model_path)
    if model is None:
        train_result = train_from_docs(docs, model_path=model_path)
        if not train_result["ok"]:
            return {"ok": False, "model_path": None, "n_scored": 0,
                    "reason": train_result.get("reason", "skip")}
        model = load_model(model_path)
        if model is None:
            return {"ok": False, "model_path": model_path, "n_scored": 0,
                    "reason": "load_after_train_failed"}

    n = 0
    for d in docs:
        content = d.get("content", "")
        probs = _l2_predict(model, content)
        d["l2_score"] = round(probs.get("literature", 0.0), 4)
        d["l2_label"] = max(probs, key=probs.get)
        n += 1
    return {"ok": True, "model_path": model_path, "n_scored": n, "reason": None, "weight": weight}


# ── Chinese-specific heuristics (architecture §D.4) ─────────────
# Functional punctuation set for Chinese text detection — keep as data
_CN_PUNCT = "。，！？、；：\"'（）《》【】—…·"

def _latin_ratio(t: str) -> float:
    """Ratio of ASCII Latin letters in the text; 0.0 for empty input."""
    if not t:
        return 0.0
    lat = sum(1 for c in t if ('A' <= c <= 'Z') or ('a' <= c <= 'z'))
    return lat / max(len(t), 1)


def _cjk_punct_ratio(t: str) -> float:
    """Ratio of Chinese punctuation marks in the text; 0.0 for empty input."""
    if not t:
        return 0.0
    n = sum(1 for c in t if c in _CN_PUNCT)
    return n / max(len(t), 1)


def _4gram_repetition(t: str) -> float:
    """Character-level 4-gram repetition ratio (inverse: 1 - unique/total)"""
    t = re.sub(r"\s+", "", t)
    if len(t) < 4:
        return 0.0
    grams = [t[i:i+4] for i in range(len(t) - 3)]
    return 1.0 - len(set(grams)) / max(len(grams), 1)


def chinese_specific_score(text: str) -> Tuple[float, str]:
    """Return (score, reason_or_None). Follows §D.4:
      - CJK-Latin mix ratio <= 0.40 (reject if latin ratio too high)
      - Chinese punctuation >= 0.02 (reject if punct ratio too low)
      - 4-gram repetition <= 0.25 (reject if too high, but passes extra check)
    """
    if not text or len(text) < 50:
        return 0.5, None  # too short to audit
    lat = _latin_ratio(text)
    if lat > 0.40:
        return 0.0, f"D.4 latin_ratio {lat:.2f} > 0.40 (machine-translated/scrambled)"
    cn_punct = _cjk_punct_ratio(text)
    # lingxi 2026-08-13 fix: threshold 0.005->0.001 + length 200->500; the old rule
    # falsely rejected short-drama scene descriptions (many short sentences, low
    # Chinese punctuation density, but normal chinese_ratio 0.69)
    if cn_punct < 0.001 and len(text) > 500:
        return 0.0, f"D.4 cjk_punct_ratio {cn_punct:.4f} < 0.001 (no chinese punctuation)"
    rep4 = _4gram_repetition(text)
    if rep4 > 0.85:  # 4-gram is sensitive on long literary docs (repeated verse/flowery prose is normal); only reject true spam
        return 0.0, f"D.4 char_4gram_rep {rep4:.2f} > 0.85 (spam/cheering)"
    # Bonus: high Chinese punctuation density + moderate latin
    bonus = 0.0
    if 0.01 <= cn_punct <= 0.10:
        bonus += 0.05  # punctuation density of natural literary text
    if lat < 0.05:
        bonus += 0.05  # nearly pure Chinese
    return min(1.0, 0.5 + bonus), None
