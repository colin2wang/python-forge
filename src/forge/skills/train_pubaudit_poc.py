"""train_pubaudit_poc.py — publication audit SLM real training PoC launcher

Strategy: don't wait for corpus completion, immediately use existing 552 entries + 7B/8B Instruct base + DoRA r=32 + CoT v2 prompt to run 1 epoch.
Purpose: verify castxin + v2 prompt + training data full chain can run through, produce first PubAudit checkpoint.

Note: here uses Qwen3-8B-Instruct rather than Qwen3-1.7B-Base (because 1.7B hasn't been converted to GGUF for ollama yet, 8B Instruct is ready and can run immediately).
Real training target (1.7B DoRA) see castxin Goal yaml, to be started later in castxin loop.

Write-back location: ~/.forge/skills/train_pubaudit_poc.py
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from typing import Any, Dict, List


# ============================================================
# 1. config
# ============================================================

RAW_DIR = os.path.expanduser("~/.forge/data/training/raw/pubaudit")
GOAL_YAML = os.path.expanduser("~/.forge/config/goals/zhongxuanbu_pubaudit_v1.yaml")
V2_PROMPT = os.path.expanduser("~/.forge/config/prompts/pages-audit-v2-cot.txt")
OUTPUT_DIR = os.path.expanduser("~/.forge/data/training/sft_train.jsonl")


# ============================================================
# 2. Data aggregation -> SFT jsonl
# ============================================================

def read_jsonl(path: str) -> List[Dict[str, Any]]:
    """Read JSONL file, skip unparseable lines."""
    out = []
    if not os.path.isfile(path):
        return out
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except Exception:
                continue
    return out


def read_json_files_in_dir(d: str) -> List[Dict[str, Any]]:
    """Read all samples from violation_corpus / industry_corpus (one JSON per entry)."""
    out = []
    if not os.path.isdir(d):
        return out
    for fn in sorted(os.listdir(d)):
        path = os.path.join(d, fn)
        if not (fn.endswith(".json") or fn.endswith(".jsonl")):
            continue
        try:
            if fn.endswith(".json"):
                with open(path, "r", encoding="utf-8") as f:
                    d_obj = json.load(f)
                if isinstance(d_obj, list):
                    out.extend(d_obj)
                elif isinstance(d_obj, dict):
                    out.append(d_obj)
            else:  # jsonl
                with open(path, "r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if line:
                            try:
                                out.append(json.loads(line))
                            except Exception:
                                pass
        except Exception:
            pass
    return out


def load_v2_prompt_template() -> str:
    """Load v2 prompt template file."""
    if not os.path.isfile(V2_PROMPT):
        return ""
    with open(V2_PROMPT, "r", encoding="utf-8") as f:
        return f.read()


def to_sft(sample: Dict[str, Any], tpl: str) -> Dict[str, Any]:
    """Convert a sample (any schema) to messages:[system, user, assistant] format.

    Supports input sample fields:
      {prompt, response}  -> use directly
      {raw_text, judgment_logic, implicit_meaning, ...} -> compose prompt/response
      {law_name, article, full_text} -> statute: use full_text as pageText, response = the entry itself
    """
    # Existing 240 synth.jsonl directly have prompt+response
    if "prompt" in sample and "response" in sample:
        return {"messages": [
            {"role": "system", "content": tpl.split("[user]")[0].replace("[system]\n", "").strip()},
            {"role": "user", "content": sample["prompt"]},
            {"role": "assistant", "content": sample["response"]},
        ]}

    # Classical literature / implicit violations -> compose prompt question + response answer
    if "raw_text" in sample:
        prompt = (
            "文件名: 金瓶梅（崇祯本）\n"
            "页码: 第 130 页 / 共 667 页\n"
            "作者: 兰陵笑笑生\n"
            "主题: 古典小说\n\n"
            "待审文本内容:\n" + str(sample.get("raw_text", ""))[:1500]
        )
        # Fill implicit judgment logic chain into assistant
        response = sample.get("judgment_logic") or sample.get("implicit_meaning") or ""
        if not response:
            return None
        return {"messages": [
            {"role": "system", "content": tpl.split("[user]")[0].replace("[system]\n", "").strip()},
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": response},
        ]}

    # Statute (legal_corpus) -> statute -> use full_text as pageText, response is the statute itself
    if "full_text" in sample:
        prompt = (
            "文件名: 法规节选\n"
            "页码: 单条\n"
            "主题: 法条查询\n\n"
            "待审内容:\n" + str(sample.get("full_text", ""))[:1500]
        )
        response = (
            "{\"chain_of_thought\":{\"literal_meaning\":\"" +
            (sample.get("article", "第X条") or "").replace('"', '\\"') +
            ": 法规原文摘录\",\"potential_intent\":\"法规本身无违规含义\",\"regulation_match\":\"" +
            str(sample.get("law_name", "")) + " " + str(sample.get("article", "")).replace('"', '\\"') +
            "\",\"judgment_argument\":\"该法条为公开发布的法规原文, 无违规内容, 不构成审查对象。依据《出版管理条例》第25条各款, 此文本无违规风险点\",\"confidence_reasoning\":\"法规文本本身是中性的, 置信度 1.00 不适用, 应当 PASS\"},"
            "\"total_issues\":0,\"overall_risk_level\":\"NONE\",\"issues\":[]}"
        )
        return {"messages": [
            {"role": "system", "content": tpl.split("[user]")[0].replace("[system]\n", "").strip()},
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": response},
        ]}

    # Industry norm / case law -> similar to statute handling
    if "core_articles" in sample or "judgment_holding" in sample:
        article_str = ""
        if "core_articles" in sample and sample["core_articles"]:
            article_str = sample["core_articles"][0].get("text", "")[:800]
        elif "judgment_holding" in sample:
            article_str = sample["judgment_holding"][:800]
        if not article_str:
            return None
        prompt = (
            "文件名: " + str(sample.get("rule_name") or sample.get("case_no", "")) + "\n"
            "主题: 规则/判例参考\n\n"
            "待审内容:\n" + article_str
        )
        # Simplified training response
        response = (
            "{\"chain_of_thought\":{\"literal_meaning\":\"行业规范/判例原文摘录\","
            "\"potential_intent\":\"规则/判例本身无违规含义, 用于训练模型理解法规语境\","
            "\"regulation_match\":\"" + str(sample.get("issuing_org", "")) + " " +
            str(sample.get("rule_id", "")) + "\","
            "\"judgment_argument\":\"规则文本本身用于模型参考, 不构成违规审查对象\","
            "\"confidence_reasoning\":\"置信度 1.00, PASS\"},"
            "\"total_issues\":0,\"overall_risk_level\":\"NONE\",\"issues\":[]}"
        )
        return {"messages": [
            {"role": "system", "content": tpl.split("[user]")[0].replace("[system]\n", "").strip()},
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": response},
        ]}

    return None


# ============================================================
# 3. main: compose 1 sft_train.jsonl, then call castxin loop to run training
# ============================================================

def main() -> None:
    """Main: aggregate sources into SFT jsonl, check minimum data volume."""
    print("=" * 60)
    print("Publication audit SLM · training PoC launcher (21:45)")
    print("=" * 60)

    tpl = load_v2_prompt_template()
    if not tpl:
        print("❌ v2 prompt missing")
        return
    print(f"v2 prompt: {len(tpl)} chars")

    sft_data: List[Dict[str, Any]] = []
    counts = {}

    # 5 sources: synthetic + slice_judge + legal + violation_corpus + industry_corpus
    sources = {
        "synthetic/pubaudit_synth.jsonl": "synth",
        "synthetic/pubaudit_slice_judge.jsonl": "slice",
        "legal": "legal",
        "implicit": "implicit",
        "industry": "industry",
    }
    for src_rel, label in sources.items():
        src = os.path.join(RAW_DIR, src_rel)
        if not os.path.isfile(src) and not os.path.isdir(src):
            print(f"  ⚠️ missing: {src_rel}")
            continue
        # Is a file
        if os.path.isfile(src):
            samples = read_jsonl(src)
        # Is a directory
        else:
            samples = read_json_files_in_dir(src)
        n_before = len(sft_data)
        for s in samples:
            out = to_sft(s, tpl)
            if out:
                sft_data.append(out)
        n_after = len(sft_data)
        counts[label] = (n_after - n_before, len(samples))
        print(f"   [{label:<10}] {n_after - n_before:>5}/{len(samples):>3} samples into SFT")

    # Write sft_train.jsonl
    out_path = OUTPUT_DIR
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for s in sft_data:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    print(f"\n✅ total {len(sft_data)} SFT training samples -> {out_path}")

    # Check minimum data volume
    if len(sft_data) < 50:
        print(f"❌ data insufficient (< 50 entries), cannot start training")
        return

    # Trigger castxin loop (forge timer already configured, it reads agent.yaml -> goal.yaml -> start training)
    print(f"\nNext step: castxin loop will auto-start training within 30 minutes")
    print(f"To trigger immediately:  systemctl restart forge.timer")
    print(f"          or:  cd ~/.forge && python forge.py --sense-only (dry run)")


if __name__ == "__main__":
    main()