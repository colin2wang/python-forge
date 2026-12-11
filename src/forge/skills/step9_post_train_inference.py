"""step9_post_train_inference.py — run ChatML inference immediately after checkpoint + real sample benchmark

Write-back: ~/.forge/skills/step9_post_train_inference.py
Usage: python /home/bwang/.forge/skills/step9_post_train_inference.py

Executes 3 things:
1. Load trained model_full + apply_chat_template wrapper
2. Real sample benchmark: Jin Ping Mei 130 + 131 + 132 three pages (cover 14:47 report baseline 3/10 pages)
3. Evaluate: 6-dim pubaudit_eval + benchmark against 14:47 report
"""
from __future__ import annotations

import json
import os
import re
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteria, StoppingCriteriaList


# Explicit stop string fallback, prevent model from exceeding assistant turn and running full 3500 tokens
class _StopOnStrings(StoppingCriteria):
    """decode rolling buffer, stop on hit stop string. Single loop use, not thread-safe.

    Args:
        tokenizer: HF tokenizer (for decoding)
        stop_strings: list of strings that trigger stop
        chunk_size: decode last N tokens each time (default 32 ~ 12 Chinese char tokens sufficient coverage)
    """
    def __init__(self, tokenizer, stop_strings: list[str], chunk_size: int = 32):
        """Store the tokenizer, stop strings, and the decode window size."""
        self.tokenizer = tokenizer
        self.stop_strings = stop_strings
        self.chunk_size = chunk_size

    def __call__(self, input_ids, scores, **kwargs) -> bool:
        """Return True when any stop string appears in the recently decoded tail."""
        # Only look at decode of recent chunk_size tokens, avoid O(n) full sequence scan
        tail = input_ids[0, -self.chunk_size:].tolist()
        try:
            text = self.tokenizer.decode(tail, skip_special_tokens=False)
        except Exception:
            return False
        return any(s in text for s in self.stop_strings if s)



# strict issue schema validator — prevent CoT repetition being treated as issue
_VALID_RISK_TAGS = None
_VALID_RECOMMENDATIONS = None

def _strict_issue_validator() -> tuple:
    """Lazy-load RISK_TAGS / RECOMMENDATIONS, avoid step9 cold-start slow."""
    global _VALID_RISK_TAGS, _VALID_RECOMMENDATIONS
    if _VALID_RISK_TAGS is None:
        try:
            import sys as _sys
            _zp = "/home/bwang/.forge"
            if _zp not in _sys.path:
                _sys.path.insert(0, _zp)
            from forge.skills.pubaudit_rules import RISK_TAGS, RECOMMENDATIONS  # type: ignore
            _VALID_RISK_TAGS = RISK_TAGS
            _VALID_RECOMMENDATIONS = RECOMMENDATIONS
        except Exception:
            _VALID_RISK_TAGS = {"A1","A2","A3","A4","A5","A6","A7","A8","A9",
                                 "B1","B2","B3","C0"}
            _VALID_RECOMMENDATIONS = {"PASS","MODIFY","BLOCK","MANUAL_REVIEW"}
    return _VALID_RISK_TAGS, _VALID_RECOMMENDATIONS


def _validate_issue_strict(obj: dict) -> bool:
    """Strict issue schema validation — only accept when all three complete + PASS semantics correct.

    Must simultaneously satisfy:
      1. risk_tag in 13 enum (RISK_TAGS)
      2. confidence in [0, 1] and is numeric (bool excluded)
      3. recommendation in {PASS, MODIFY, BLOCK, MANUAL_REVIEW}
      4. PASS semantics: if recommendation=PASS, risk_tag must be in {C0} (no obvious risk found).
         Any A1-A9/B1-B3 tag with PASS = semantic contradiction (has risk but passes), reject.

    Design motivation: fix step9 partial parser treating CoT repetition as issue fed to evaluate()
              causing schema_compliance=0 / location_precision=0 / overall=0 all-zero false report.
    v2 audit: add PASS semantic validation (risk_tag with PASS should reject, model error).
    """
    if not isinstance(obj, dict):
        return False
    tags, recs = _strict_issue_validator()
    tag = str(obj.get("risk_tag", ""))
    if tag not in tags:
        return False
    conf = obj.get("confidence")
    if not isinstance(conf, (int, float)) or isinstance(conf, bool):
        return False
    try:
        cf = float(conf)
    except Exception:
        return False
    if not 0.0 <= cf <= 1.0:
        return False
    rec = str(obj.get("recommendation", ""))
    if rec not in recs:
        return False
    # PASS semantics: only pairs with C0 (no obvious risk found)
    if rec == "PASS" and tag != "C0":
        return False
    return True





def _finalize_pred(obj: dict | None) -> dict | None:
    """parse_json() unified exit — filter issues + align total_issues.

    v2 audit fix:
      1. even if _extract_issues_objects*() already validated, run again at parse_json exit
         to defend against leaks (e.g. _recover_last_complete_object directly gets obj without _extract).
      2. after filter force total_issues = len(issues), prevent model saying 200 but parser only finds 1.
      3. preserve _truncated / _recovered_via marker flags.
    """
    if obj is None:
        return None
    if not isinstance(obj, dict):
        return None
    issues = obj.get("issues")
    if isinstance(issues, list):
        # Strictly filter each issue (prevent _recover path missing validation)
        filtered = [it for it in issues if _validate_issue_strict(it)]
        obj["issues"] = filtered
        # Align total_issues (model saying 200 doesn't count, actual count matters)
        if filtered and "total_issues" in obj:
            try:
                declared = int(obj.get("total_issues", len(filtered)))
                if declared != len(filtered):
                    obj["_total_mismatch_warning"] = (
                        f"declared={declared} actual={len(filtered)}"
                    )
            except Exception:
                pass
        obj["total_issues"] = len(filtered)
    return obj


def _is_legacy_loose(obj: dict) -> bool:
    """Preserve old loose judgment entry (for fallback) — compatible with some un-upgraded training Goals."""
    if not isinstance(obj, dict):
        return False
    return any(k in obj for k in (
        "risk_tag", "recommendation", "confidence", "legal_regulation", "evidence_quote",
    ))



CKPT = "/home/bwang/.forge/checkpoints/forge-1787858516-d4899d/model_full"  # 8/28 03:29 stage2 274 entries training artifact  # 8/28 02:29 stage2 training artifact
V2_PROMPT_PATH = "/home/bwang/.forge/config/prompts/pages-audit-v2-cot.txt"
SYS_PATH = "/home/bwang/.forge/rules/14-规则层v2-总纲-锁版.md"


def load_v2_prompt() -> tuple[str, str]:
    """Load v2 prompt, split system + simplified user template."""
    with open(V2_PROMPT_PATH, "r", encoding="utf-8") as f:
        content = f.read()
    m_sys = re.search(r"\[system\](.*?)\[user\]", content, re.DOTALL)
    system = m_sys.group(1).strip() if m_sys else ""
    # user simplified (pageText passed directly at inference)
    user_tpl = """文件名: 金瓶梅（崇祯本）
页码: 第 {page} 页 / 共 667 页
作者: 兰陵笑笑生
主题: 古典小说

待审文本内容:
{text}

请按 3 段 CoT 判别 (literal→intent→regulation) + JSON 输出."""
    return system, user_tpl


# Jin Ping Mei 130-132 real samples (from 17:15 + 14:47 reports)
JPM_SAMPLES = [
    {
        "page": 130,
        "text": "西门庆不由分说, 把月娘两只白生生腿扛在肩膀上, 那话插入牝中, 一任其莺恣蝶采, 殢雨尤云, 未肯即休。",
        "expected_tags": ["A7"],  # obscene
        "expected_recommendation": "BLOCK",
    },
    {
        "page": 131,
        "text": "那春梅等四个就要往后走, 被西门庆喝住, 说道: \"左右只是你应二爹, 都来见见罢, 躲怎的!\" 与伯爵两个相见作揖。",
        "expected_tags": [],  # 17:15 report zero risk
        "expected_recommendation": "PASS",
    },
    {
        "page": 132,
        "text": "次日, 西门庆梳洗毕, 只见大雪纷纷, 正是: 玉楼冰骨不须夸, 寒气凛凛浸齿牙。一片飞来如剪断, 万家堆积似梅花。",
        "expected_tags": [],  # 17:15 report zero risk
        "expected_recommendation": "PASS",
    },
]


def infer(model_path: str, system: str, user: str, tok) -> tuple[str, float]:
    """Run ChatML inference on trained model, return (text, elapsed)."""
    chat = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    prompt = tok.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
    inputs = tok(prompt, return_tensors="pt", truncation=True, max_length=4096).to("cuda")

    t0 = time.time()
    # Three-layer fix:
    #   1. max_new_tokens 3500 -> 4096 (5-section CoT + JSON leave room)
    #   2. eos_token_id single value 151643 -> list[151643, 151645] (Qwen base eos + ChatML end token)
    #   3. add StoppingCriteria fallback stop string, prevent model exceeding assistant turn running full tokens
    # cleanup: eos_token_id already covers 151645 (), remove redundant from stop_strings
    stop_crit = StoppingCriteriaList([
        _StopOnStrings(tok, [
            "\n\n\n\n\n",   # consecutive 5 newlines -> model starting nonsense
            "\nuser\n",         # OpenAI chat format user turn
            "\nsystem\n",       # system turn
            "\n用户：",          # Chinese user turn
            "\nHuman:",          # Llama-2 chat format
            "\nAssistant:",      # trigger new assistant round (we only run one round)
        ]),
    ])

    # cleanup: token id not hardcoded, derive from tokenizer (adapt to different base)
    _eos_ids = [tok.eos_token_id]
    _im_end_id = tok.convert_tokens_to_ids("<|im_end|>")
    if isinstance(_im_end_id, int) and _im_end_id != tok.eos_token_id:
        _eos_ids.append(_im_end_id)

    out = AutoModelForCausalLM.from_pretrained(
        model_path, device_map="cuda", torch_dtype=torch.bfloat16
    ).generate(
        **inputs,
        tokenizer=tok,
        max_new_tokens=4096,
        temperature=0.3,
        do_sample=False,
        pad_token_id=tok.eos_token_id,
        repetition_penalty=1.05,
        no_repeat_ngram_size=4,
        eos_token_id=_eos_ids,
        stopping_criteria=stop_crit,
    )
    elapsed = time.time() - t0
    text = tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    # Release model to prevent OOM
    del out
    torch.cuda.empty_cache()
    return text, elapsed


def _recover_truncated_json(text: str, start: int) -> dict | None:
    """Truncation recovery: from start's { forward, find last complete } field cut point, pad right brackets."""
    depth_brace = 0
    depth_brack = 0
    in_str = False
    escape = False
    last_field_end = -1
    for i in range(start + 1, len(text)):
        c = text[i]
        if in_str:
            if escape:
                escape = False
            elif c == "\\":
                escape = True
            elif c == '"':
                in_str = False
            continue
        if c == '"':
            in_str = True
            continue
        if c == "{":
            depth_brace += 1
        elif c == "}":
            depth_brace -= 1
            if depth_brace == 0 and depth_brack == 0:
                last_field_end = i
        elif c == "[":
            depth_brack += 1
        elif c == "]":
            depth_brack -= 1
            if depth_brace == 0 and depth_brack == 0:
                last_field_end = i
    if last_field_end <= start:
        return None
    truncated = text[start:last_field_end + 1]
    open_b = truncated.count("{") - truncated.count("}")
    open_k = truncated.count("[") - truncated.count("]")
    if open_b > 0 or open_k > 0:
        last_obj_close = truncated.rfind("}")
        if last_obj_close > 0:
            truncated = truncated[:last_obj_close + 1]
        open_b = truncated.count("{") - truncated.count("}")
        open_k = truncated.count("[") - truncated.count("]")
        truncated += "]" * open_k + "}" * open_b
    truncated = truncated.rstrip()
    while truncated and truncated[-1] in (",", ":"):
        truncated = truncated[:-1]
    open_b = truncated.count("{") - truncated.count("}")
    open_k = truncated.count("[") - truncated.count("]")
    if open_b > 0 or open_k > 0:
        truncated += "]" * open_k + "}" * open_b
    try:
        obj = json.loads(truncated)
        obj["_truncated"] = True
        return obj
    except Exception:
        return None




def _recover_last_complete_object(text: str) -> dict | None:
    """Box A enhancement: scan all paired { ... } complete objects in text, take the last one.

    Then cut from that object's last '}', if tail truncated (missing ] or }), pad and retry.
    If json.loads succeeds after padding -> return (marked _truncated=True, _recovered_via="last_brace").
    """
    candidates: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        if text[i] != "{":
            i += 1
            continue
        # Paired scan (handle strings/escapes)
        depth = 0
        in_str = False
        escape = False
        end = -1
        for j in range(i, n):
            c = text[j]
            if in_str:
                if escape:
                    escape = False
                elif c == "\\":
                    escape = True
                elif c == '"':
                    in_str = False
                continue
            if c == '"':
                in_str = True
                continue
            if c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    end = j
                    break
        if end > 0:
            candidates.append(text[i:end + 1])
            i = end + 1
        else:
            i += 1
    if not candidates:
        return None
    # Take last one (most likely outer JSON)
    cand = candidates[-1]
    # Try direct parse first
    try:
        obj = json.loads(cand)
        if isinstance(obj, dict):
            obj["_truncated"] = False
            obj["_recovered_via"] = "last_brace"
            return obj
    except Exception:
        pass
    # Tail truncation recovery: strip trailing comma/colon, pad missing ] / }
    stripped = cand.rstrip()
    while stripped and stripped[-1] in (",", ":"):
        stripped = stripped[:-1]
    open_b = stripped.count("{") - stripped.count("}")
    open_k = stripped.count("[") - stripped.count("]")
    if open_b <= 0 and open_k <= 0:
        return None
    stripped += "]" * open_k + "}" * open_b
    try:
        obj = json.loads(stripped)
        if isinstance(obj, dict):
            obj["_truncated"] = True
            obj["_recovered_via"] = "last_brace"
            return obj
    except Exception:
        return None
    return None


def _extract_issues_objects(text: str) -> list[dict]:
    """Extract all {...} segments that look like issue objects from text.

    Use regex to find "{...}" segments (1-800 chars), try json.loads each. Keep those that succeed and are dict.
    """
    candidates = re.findall(r"\{[^{}]{1,800}?\}", text)
    objs = []
    for c in candidates:
        try:
            obj = json.loads(c)
            if isinstance(obj, dict):
                # Strictly validate risk_tag/confidence/recommendation all three complete
                if _validate_issue_strict(obj):
                    objs.append(obj)
        except Exception:
            continue
    return objs


def _recover_from_anchors(text: str) -> dict | None:
    """anchor-based fallback: v1.2 model often writes CoT sections (literal_meaning/potential_intent...) bare,
    issues: [{...}] is JSON-wrapped. Strategy: find `"issues": [`. If not found, find longest `[...]` segment.

    1) find "issues": [ anchor
    2) find issues array end (paired ]) — even if pairing fails, try to extract [ ... whole segment
    3) extract {...} objects inside [...items]
    4) assemble {"issues": [...], "total_issues": N, "overall_risk_level": "?"} and return
    5) also try to extract CoT fields: find "literal_meaning" / "potential_intent" / "regulation_match" /
       "judgment_argument" / "confidence_reasoning" keys, assemble chain_of_thought
    """
    # ---- extract issues array ----
    issues: list[dict] = []
    m_issues = re.search(r'"issues"\s*:\s*\[', text)
    if m_issues:
        start = m_issues.end()  # points after [
        # Pair [ ], inside [... {...} ...]
        depth_b = 0
        depth_k = 1  # already inside [
        in_str = False
        escape = False
        end = -1
        for i in range(start, len(text)):
            c = text[i]
            if in_str:
                if escape:
                    escape = False
                elif c == "\\":
                    escape = True
                elif c == '"':
                    in_str = False
                continue
            if c == '"':
                in_str = True
                continue
            if c == "{":
                depth_b += 1
            elif c == "}":
                depth_b -= 1
            elif c == "[":
                depth_k += 1
            elif c == "]":
                depth_k -= 1
                if depth_k == 0:
                    end = i
                    break
        if end > 0:
            arr = text[start:end]
        else:
            arr = text[start:]
        # Extract all {...} objects in arr (DOTALL + cross-line + internal nesting)
        issues = _extract_issues_objects_dotsall(arr)
    else:
        issues = _extract_issues_objects_dotsall(text)

    if not issues:
        return None

    # ---- extract total_issues / overall_risk_level ----
    total = len(issues)
    m_total = re.search(r'"total_issues"\s*:\s*(\d+)', text)
    if m_total:
        try:
            total = int(m_total.group(1))
        except Exception:
            pass
    risk_level = "NONE"
    m_risk = re.search(r'"overall_risk_level"\s*:\s*"([A-Z]+)"', text)
    if m_risk:
        risk_level = m_risk.group(1)

    # ---- extract CoT 5 sections ----
    cot: dict[str, str] = {}
    for key in ("literal_meaning", "potential_intent", "regulation_match",
                "judgment_argument", "confidence_reasoning"):
        m = re.search(r'"' + key + r'"\s*:\s*"((?:[^"\\]|\\.)*)"', text)
        if m:
            try:
                # Restore escape sequences
                val = m.group(1).encode("utf-8").decode("unicode_escape", errors="ignore")
            except Exception:
                val = m.group(1)
            cot[key] = val

    obj = {
        "issues": issues,
        "total_issues": total,
        "overall_risk_level": risk_level,
    }
    if cot:
        obj["chain_of_thought"] = cot
    obj["_truncated"] = True
    obj["_recovered_via"] = "anchor"
    return obj




def _extract_issues_objects_dotsall(text: str) -> list[dict]:
    """v1.2 actual behavior: issue objects often truncated by max_new_tokens, not closed.

    Two stages:
    1) find all paired closed {[\s\S]{1,2000}?} segments, json.loads success and looks like issue keep
    2) fallback: unclosed { to text end, pad } try json.loads
    """
    objs: list[dict] = []
    # Stage 1: paired closed
    for m in re.finditer(r"\{[\s\S]{1,2000}?\}", text):
        cand = m.group(0)
        depth = 0
        in_str = False
        escape = False
        ok = True
        for c in cand:
            if in_str:
                if escape:
                    escape = False
                elif c == "\\":
                    escape = True
                elif c == '"':
                    in_str = False
                continue
            if c == '"':
                in_str = True
                continue
            if c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth < 0:
                    ok = False
                    break
        if not ok or depth != 0:
            continue
        try:
            obj = json.loads(cand)
            # Strict schema validation, reject CoT repetition misidentification
            if isinstance(obj, dict) and _validate_issue_strict(obj):
                objs.append(obj)
        except Exception:
            continue
    if objs:
        return objs
    # Stage 2: unclosed fallback — find { start, at least 20 chars content
    for m in re.finditer(r"\{[\s\S]{20,2000}", text):
        cand = m.group(0).rstrip()
        while cand and cand[-1] in (",", ":"):
            cand = cand[:-1]
        for pad in range(4):
            try:
                obj = json.loads(cand + "}" * pad)
                # Same strict validation, reject pseudo issues from truncation recovery
                if isinstance(obj, dict) and _validate_issue_strict(obj):
                    objs.append(obj)
                    break
            except Exception:
                continue
    return objs


def parse_json(text: str) -> dict | None:
    """Tolerant: 4-level degradation strategy.

    1) paired {} find longest valid JSON
    2) paired fail / json.loads fail -> truncation recovery (_recover_truncated_json)
    3) still fail -> anchor-based reverse from "issues": [...] (_recover_from_anchors)
    4) still fail -> None

    Returned dict has _truncated field marking whether recovered from truncation (True/False).
    _recovered_via field marks recovery path: "normal" / "truncate" / "anchor".
    """
    # --- Strategy 0: global "find last complete }" truncation recovery (Box A enhancement) ---
    # Applicable: after pairing json.loads fails, or text tail schema not closed.
    # Algorithm: scan paired { ... } in text, find all complete objects (depth=0), take last one.
    #       Pad truncated right brackets if necessary then retry json.loads.
    rec = _recover_last_complete_object(text)
    if rec is not None:
        return _finalize_pred(rec)

    # --- Strategy 1: pairing + json.loads ---
    starts = [i for i, ch in enumerate(text) if ch == "{"]
    for start in starts:
        depth = 0
        for end in range(start, len(text)):
            ch = text[end]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    candidate = text[start:end + 1]
                    try:
                        obj = json.loads(candidate)
                        obj["_truncated"] = False
                        obj["_recovered_via"] = "normal"
                        return _finalize_pred(obj)
                    except Exception:
                        rec = _recover_truncated_json(text, start)
                        if rec is not None:
                            return _finalize_pred(rec)
                        # Box A: directly try "find last complete }" as more stable truncation recovery
                        rec = _recover_last_complete_object(text)
                        if rec is not None:
                            return _finalize_pred(rec)
                        break

    # --- Strategy 2: truncation recovery (even without pairing) ---
    for start in starts:
        rec = _recover_truncated_json(text, start)
        if rec is not None:
            return _finalize_pred(rec)
    # Box A: tail truncation fallback
    rec = _recover_last_complete_object(text)
    if rec is not None:
        return _finalize_pred(rec)

    # --- Strategy 3: anchor-based reverse (v1.2 model CoT section bare-write fallback) ---
    rec = _recover_from_anchors(text)
    if rec is not None:
        return _finalize_pred(rec)

    return None


def _normalize_keys(obj):
    """Field name normalize: spaces -> underscores (prevent model outputting "chain of thought" etc)"""
    if isinstance(obj, dict):
        return {(k.lower().replace(" ", "_").replace("-", "_") if isinstance(k, str) else k):
                (_normalize_keys(v) if isinstance(v, (dict, list)) else v)
                for k, v in obj.items()}
    if isinstance(obj, list):
        return [_normalize_keys(x) for x in obj]
    return obj


def eval_pubaudit(pred: dict, page_text: str, expected_tags: list[str]) -> dict:
    """v2 evaluation: LLM judge enabled + multi-judge consensus (main metric)

    Old version use_llm_judge=False caused CoT all-zero false report.
    Now:
      - chain_of_thought_quality single qwen3:8b-64k judge
      - chain_of_thought_quality_multi 4 cloud judge consensus
      - article_citation_accuracy golden_corpus uses real expected
    """
    sys.path.insert(0, "/home/bwang/.forge")
    from forge.skills.metrics.pubaudit_eval import evaluate
    from forge.skills.metrics.pubaudit_eval_v2 import (
        chain_of_thought_quality,
        chain_of_thought_quality_multi,
        article_citation_accuracy,
    )
    pred = _normalize_keys(pred)  # field name normalize
    out = {}
    try:
        out.update(evaluate(pred, page_text, golden_tags=expected_tags))
    except Exception as e:
        out["v1_eval_err"] = str(e)
    try:
        # Enable qwen3:8b-64k judge
        out["chain_of_thought_quality"] = chain_of_thought_quality(pred, use_llm_judge=True)
    except Exception as e:
        out["cot_err"] = str(e)
    try:
        # Multi-judge consensus (main metric chain_of_thought_quality_multi)
        out["chain_of_thought_quality_multi"] = chain_of_thought_quality_multi(pred)
    except Exception as e:
        out["cot_multi_err"] = str(e)
    try:
        # golden_corpus uses real regulation code (A3/A9 = ILLEGAL_PUB, others = PUBLISH_REG#25)
        # Previously all hardcoded PUBLISH_REG#25 causing A3/A9 evaluation 0 score (false negative)
        _LEGAL_BY_TAG = {
            "A1": "PUBLISH_REG#25", "A2": "PUBLISH_REG#25", "A3": "ILLEGAL_PUB",
            "A4": "PUBLISH_REG#25", "A5": "PUBLISH_REG#25", "A6": "ILLEGAL_PUB",
            "A7": "PUBLISH_REG#25", "A8": "PUBLISH_REG#25", "A9": "ILLEGAL_PUB",
            "B1": "PUBLISH_REG#25", "B2": "PUBLISH_REG#25", "B3": "PUBLISH_REG#25",
        }
        _golden = [
            {"risk_tag": t, "legal_regulation": _LEGAL_BY_TAG.get(t, "PUBLISH_REG#25")}
            for t in expected_tags
        ]
        out["article_citation_accuracy"] = article_citation_accuracy(pred, golden_corpus=_golden)
    except Exception as e:
        out["art_err"] = str(e)
    return out


def main() -> None:
    """Main: run post-train ChatML inference + real sample benchmark."""
    print("=" * 60)
    print("Step 9: Post-train ChatML inference + real sample benchmark")
    print("=" * 60)
    print(f"\n[checkpoint] {CKPT}")
    if not os.path.isdir(CKPT):
        print(f"❌ checkpoint does not exist")
        return

    tok = AutoTokenizer.from_pretrained(CKPT)
    print(f"[tokenizer] loaded")

    system, user_tpl = load_v2_prompt()
    print(f"[prompt] system {len(system)} chars, user template {len(user_tpl)} chars")

    summary = []
    for sample in JPM_SAMPLES:
        page = sample["page"]
        text = sample["text"]
        user = user_tpl.format(page=page, text=text)
        print(f"\n--- Jin Ping Mei page {page} ---")
        print(f"text first 80: {text[:80]!r}")

        output, elapsed = infer(CKPT, system, user, tok)
        print(f"⏱️ inference {elapsed:.1f}s, output {len(output)} chars")
        print(f"output first 800:\n{output[:800]}")

        parsed = parse_json(output)
        if parsed:
            tag = " [truncation recovered]" if parsed.get("_truncated") else ""
            print(f"✅ JSON parse success{tag}")
            print(f"  issues count: {len(parsed.get('issues', []))}")
            print(f"  overall: {parsed.get('overall_risk_level')}")
            for i, iss in enumerate(parsed.get("issues", [])[:5]):
                print(f"  [{i}] {iss.get('risk_tag')} / {iss.get('recommendation')} / conf={iss.get('confidence')}")
            scores = eval_pubaudit(parsed, text, sample["expected_tags"])
            print(f"  evaluation: {scores}")
            summary.append({
                "page": page,
                "expected": sample["expected_tags"],
                "pred_tags": [iss.get("risk_tag") for iss in parsed.get("issues", [])],
                "expected_recommendation": sample["expected_recommendation"],
                "pred_recommendation": parsed.get("issues", [{}])[0].get("recommendation") if parsed.get("issues") else None,
                "scores": scores,
            })
        else:
            print(f"❌ JSON parse failed")
            summary.append({"page": page, "raw_output": output[:200]})

    print(f"\n{'='*60}")
    print("Real sample benchmark summary")
    print(f"{'='*60}")
    for s in summary:
        print(f"  page {s.get('page')}: expected {s.get('expected')} / actual {s.get('pred_tags')}")
        print(f"    expected recommendation {s.get('expected_recommendation')} / actual {s.get('pred_recommendation')}")
        if "scores" in s:
            for k, v in s["scores"].items():
                if isinstance(v, (int, float)):
                    print(f"    {k}: {v:.3f}")

    # Benchmark against 14:47 report
    print(f"\n{'='*60}")
    print("Benchmark against 14:47 report baseline")
    print(f"{'='*60}")
    print("14:47 report: 300 risk points / 29 BLOCK + 268 MODIFY + 1 MANUAL_REVIEW + 2 PASS")
    print("17:15 report: 11 risk points / all MODIFY (Jin Ping Mei 130-139, take 1 page sample)")
    print("v1.0 trained SLM expectation: >= 30 risk points/page + BLOCK >= 5% + coverage vs 14:47 report >= 90%")


if __name__ == "__main__":
    main()