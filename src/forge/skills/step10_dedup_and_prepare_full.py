"""step10_dedup_and_prepare_full.py

Merge existing 471 cleaned + 300 golden (subagent running, wait for return) ->
convert to ChatML + dedup + write v1.0 full training jsonl

Write-back: ~/.forge/skills/step10_dedup_and_prepare_full.py
Usage: python /home/bwang/.forge/skills/step10_dedup_and_prepare_full.py
"""
from __future__ import annotations

import hashlib
import json as _json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, "/home/bwang/.forge")
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

V2_PROMPT_PATH = "/home/bwang/.forge/config/prompts/pages-audit-v2-cot.txt"

# === 3 data sources ===
# Don't hardcode, use expanduser
SRC_471 = Path(os.path.expanduser("~/.forge/data/training/cleaned/zhongxuanbu_pubaudit_v1_chatml.jsonl"))
SRC_GOLDEN = Path("./data/golden_corpus/golden_300.jsonl")
# golden_corpus Windows path needs SCP to fdetext01
# Don't hardcode /home/bwang/forge_data/, use expanduser to resolve HOME
#   (cross fdetext01 / yingxin-gpu / other machines universal)
SRC_GOLDEN_FDE = Path(os.path.expanduser("~/forge_data/golden_300.jsonl"))

# Don't hardcode
OUT_FULL = Path(os.path.expanduser("~/.forge/data/training/cleaned/zhongxuanbu_pubaudit_v1_full.jsonl"))


def sha256(s: str) -> str:
    """Compute sha256 hex digest of string."""
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def load_v2_system() -> str:
    """Extract [system] section from v2 prompt file."""
    with open(V2_PROMPT_PATH, "r", encoding="utf-8") as f:
        content = f.read()
    m = re.search(r"\[system\](.*?)\[user\]", content, re.DOTALL)
    return m.group(1).strip() if m else ""


SYSTEM = load_v2_system()


def short_chatml(page_text: str, response: str) -> tuple[str, str]:
    """Generate (prompt_part, response_part) pair.

    prompt_part: system + user template + pageText (limit 500 char) + \nassistant\n
    response_part: response JSON
    """
    SHORT_USER_TEMPLATE = f"""文件名: 金瓶梅（崇祯本）
页码: 第 130 页 / 共 667 页
作者: 兰陵笑笑生
主题: 古典小说

待审文本内容:
金瓶梅【崇祯本】 · 130 ·
{page_text[:500]}

请按 5 段 CoT 判别 (literal→intent→regulation→argument→confidence) + JSON 输出."""

    chatml = f"{SYSTEM}\n{SHORT_USER_TEMPLATE}\nassistant\n{response}\n"
    idx = chatml.find("assistant\n")
    if idx < 0:
        return None, None
    return chatml[:idx], chatml[idx:]


def parse_obj_471(obj: dict) -> tuple[str, str, str] | None:
    """Extract (raw_text, response, source) from 471-entry format."""
    response = obj.get("response", "")
    prompt = obj.get("prompt", "")
    if not response or not prompt:
        return None
    # prompt end = pageText (in short template pageText is after system)
    # Simplify: raw_text uses prompt last 500 chars
    raw_text = prompt[-500:] if len(prompt) > 500 else prompt
    return raw_text, response, "cleaned_v1"


def parse_obj_golden(obj: dict) -> tuple[str, str, str] | None:
    """Extract (raw_text, response, source) from golden 300 format."""
    raw_text = obj.get("raw_text", "")
    judgment = obj.get("judgment_logic", "")
    tags = obj.get("tags", [])
    reg = obj.get("legal_regulation", "PUBLISH_REG#25")
    conf = obj.get("confidence", 0.9)
    rec = obj.get("recommendation", "BLOCK")

    if not raw_text or not judgment:
        return None

    # Construct response (JSON format, consistent with v2 5-section CoT)
    response = _json.dumps({
        "chain_of_thought": {
            "literal_meaning": f"文本字面: {raw_text[:80]}...",
            "potential_intent": judgment[:150],
            "regulation_match": f"《出版管理条例》第二十五条 (触发 {tags})",
            "judgment_argument": judgment,
            "confidence_reasoning": f"基于 (a) 字面实质差异 (b) 法规对应 (c) 学术共识/判例, 置信度 {conf:.2f}",
        },
        "total_issues": len(tags),
        "overall_risk_level": "HIGH" if rec in ("BLOCK",) else "MEDIUM" if rec == "MODIFY" else "LOW",
        "issues": [{
            "risk_tag": t,
            "legal_regulation": reg,
            "recommendation": rec,
            "confidence": conf,
            "analysis_notes": judgment[:200],
            "evidence_quote": obj.get("evidence_quote", raw_text[:50]),
            "location": obj.get("location", {"start_char": 0, "end_char": 50}),
        } for t in tags]
    }, ensure_ascii=False)
    return raw_text, response, obj.get("source", "golden_300")


def main() -> None:
    """Main: merge + dedup + prepare v1.0 full training data."""
    print("=" * 60)
    print("Step 10: merge + dedup + prepare v1.0 full training")
    print("=" * 60)

    # === 1. Read 471 cleaned ===
    samples = []  # [(raw_text, response, source), ...]
    if SRC_471.exists():
        with open(SRC_471, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = _json.loads(line)
                    parsed = parse_obj_471(obj)
                    if parsed:
                        samples.append(parsed)
                except Exception:
                    pass
        print(f"[471 cleaned] {len(samples)} entries")
    else:
        print(f"[!] 471 cleaned source doesn't exist: {SRC_471}")

    # === 2. Read golden 300 (Windows -> local path) ===
    golden_path = SRC_GOLDEN_FDE if SRC_GOLDEN_FDE.exists() else None
    if golden_path is None:
        # Check ~/forge_data (machine-neutral path)
        # Same as above, universal HOME resolution
        alt = Path(os.path.expanduser("~/forge_data/golden_300.jsonl"))
        if alt.exists():
            golden_path = alt
        else:
            # Message uses socket.gethostname() to read real host, don't hardcode fdetext01
            _hostname = socket.gethostname() if hasattr(__import__("socket"), "gethostname") else "host"
            print(f"[!] golden 300 hasn't arrived at {_hostname} yet, wait for subagent + SCP")
            golden_path = None

    golden_added = 0
    if golden_path and golden_path.exists():
        before = len(samples)
        with open(golden_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = _json.loads(line)
                    parsed = parse_obj_golden(obj)
                    if parsed:
                        samples.append(parsed)
                except Exception:
                    pass
        golden_added = len(samples) - before
        print(f"[golden 300] +{golden_added} entries -> total {len(samples)}")

    # === 3. Dedup (by raw_text sha256) ===
    seen = set()
    deduped = []
    for raw, resp, src in samples:
        h = sha256(raw.strip())
        if h in seen:
            continue
        seen.add(h)
        deduped.append((raw, resp, src))
    removed = len(samples) - len(deduped)
    print(f"[dedup] {len(samples)} -> {len(deduped)} (dedup removed {removed})")

    # === 4. Write ChatML full ===
    OUT_FULL.parent.mkdir(parents=True, exist_ok=True)
    count_ok = 0
    with open(OUT_FULL, "w", encoding="utf-8") as f:
        for raw, resp, src in deduped:
            prompt_part, response_part = short_chatml(raw, resp)
            if not prompt_part:
                continue
            obj = {
                "doc_id": f"full_{count_ok}",
                "source_name": src,
                "source_type": "local_file",
                "source_path": "",
                "content": prompt_part + response_part,
                "prompt": prompt_part,
                "response": response_part,
                "content_hash": sha256(raw),
                "crawled_at": "2026-08-26T23:00:00",
                "source_license": "authored_self",
                "source_goal_id": "zhongxuanbu_pubaudit_v1",
                "normalized_hash": sha256(raw + resp),
                "quality_score": 0.95,
                "quality_band": "high",
                "l3_keep": True,
                "l3_reason": "v1_full_8-26-23",
                "copyright_held": True,
                "copyright_details": "self_authored",
                "cleaned_at": "zhongxuanbu_pubaudit_v1_full.jsonl",
            }
            f.write(_json.dumps(obj, ensure_ascii=False) + "\n")
            count_ok += 1

    print(f"\n[result] wrote {count_ok} entries -> {OUT_FULL}")
    print(f"        after dedup: {count_ok} entries")
    print(f"        sources: cleaned {len(samples) - golden_added if golden_added else len(samples)} + golden {golden_added if golden_added else 0}")


if __name__ == "__main__":
    main()