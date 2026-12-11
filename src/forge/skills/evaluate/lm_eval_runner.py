"""evaluate.lm_eval_runner — standard lm-eval style inference + evaluation pipeline

Responsibilities:
  - Model loading: load_base (4bit base) / load_with_adapter (LoRA) /
    load_full_model (full_ft)
  - Inference: gen (n-gram blocking + repetition_penalty, follows the model's device)
  - Evaluation prompt bank: PROMPT_BANK (narrative/description/dialogue/scene/emotion/question)
  - Multi-model comparison entry: run_eval (CLI-friendly + sub-script use)
  - CLI entry: main (python3 -m skills.evaluate --adapter X --output Y)

load_with_adapter / load_full_model / gen are reused by
custom_benchmark._pubaudit_l1_run.
Depends on base.py (adapter detection / DEFAULT_BASE / scoring functions).
"""

from __future__ import annotations
import argparse
import json
import os
import subprocess
import time

import numpy as np
if not hasattr(np, 'long'):
    np.long = np.int_
if not hasattr(np, 'ulong'):
    np.ulong = np.uint

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from forge.skills.experience_store import record_evaluation_experience

from .base import (
    DEFAULT_BASE,
    TOPIC_DRIFT_KW,
    NARRATIVE_KW,
    topic_drift_score,
    narrative_score,
    drama_l1_eval,
    _ensure_adapter_model_type,
    _strip_peft_model_type,
    _looks_like_lora_adapter,
)


def load_base(base_path: str):
    """Load the base model. Uses 4bit quantization (QLoRA) consistent with training.

    The base model loads with 4bit quantization: a 7B base in fp16 is ~14GB,
    and adding attention KV cache + adapter temporary allocation can hit OOM /
    offload_dir errors on a 16GB card. Uses BitsAndBytesConfig load_in_4bit=True
    (nf4 + double quant) consistent with training (qlora_train /
    _train_subprocess); 7B 4bit is ~4GB, easily fitting a 16GB card.

    CPU-only sandbox fallback: without CUDA, a normal fp16 load still works
    (7B fp16 = 14GB, fits a 32GB machine; fp32 would OOM).

    Ollama is stopped before evaluation to prevent OOM: the collect stage loads
    qwen3:8b-64k (10.6GB) + qwen3:14b-64k into ollama; if not stopped, only
    ~639MB VRAM remains when loading the 7B 4bit model -> OOM -> fp16 fallback
    (14GB) -> OOM again, and evaluate fails silently.
    """
    # Release ollama-occupied VRAM before evaluation (collect's audit L3 loads qwen3:8b-64k)
    try:
        _r1 = subprocess.run(["ollama", "stop", "qwen3:8b-64k"],
                             capture_output=True, timeout=30)
        _r2 = subprocess.run(["ollama", "stop", "qwen3:14b-64k"],
                             capture_output=True, timeout=30)
        print(f"[load_base] ollama stop qwen3:8b-64k rc={_r1.returncode} "
              f"qwen3:14b-64k rc={_r2.returncode} -> free VRAM for 4bit load",
              flush=True)
    except Exception as _oostop_e:
        print(f"[load_base] ollama stop failed (non-fatal, may OOM): "
              f"{type(_oostop_e).__name__}: {_oostop_e}", flush=True)

    tok = AutoTokenizer.from_pretrained(base_path, trust_remote_code=True)
    _has_cuda = torch.cuda.is_available()
    if _has_cuda:
        # GPU path: 4bit quantization + double quant + nf4 + fp16 compute (identical to training)
        from transformers import BitsAndBytesConfig
        _compute_dtype = torch.float16
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=_compute_dtype,
            bnb_4bit_use_double_quant=True,
        )
        try:
            model = AutoModelForCausalLM.from_pretrained(
                base_path,
                quantization_config=bnb_config,
                device_map={"": 0},
                torch_dtype=_compute_dtype,
                trust_remote_code=True,
            )
        except Exception as _e:
            # 4bit load failure -> fp16 fallback
            print(f"[load_base] 4bit load failed ({type(_e).__name__}: {_e}), "
                  f"fallback fp16", flush=True)
            model = AutoModelForCausalLM.from_pretrained(
                base_path, torch_dtype=torch.float16, device_map="auto",
                trust_remote_code=True,
            )
    else:
        # CPU mode detection
        print("[load_base] CUDA unavailable, falling back to CPU fp16 load", flush=True)
        model = AutoModelForCausalLM.from_pretrained(
            base_path, torch_dtype=torch.float16, device_map="cpu",
            trust_remote_code=True,
        )
    model.eval()
    return tok, model


def load_with_adapter(base_path: str, adapter_path: str):
    """Load base + LoRA adapter (PEFT wrap).

    Defensive handling: first write model_type into the adapter (written to
    base.config, not the PEFT config). Before PeftModel.from_pretrained, pop
    adapter_config.json.model_type (double insurance — if an external script
    wrote model_type into the PEFT config, it's cleaned again before loading).
    """
    _ensure_adapter_model_type(adapter_path)
    _strip_peft_model_type(adapter_path)
    tok, model = load_base(base_path)
    model = PeftModel.from_pretrained(model, adapter_path)
    model.eval()
    return tok, model


def load_full_model(model_path: str):
    """FULL FT path — direct load (no peft wrap).

    Defensive fallback: if a LoRA adapter path is mistakenly passed (detected via
    adapter_config.json + adapter_model.safetensors), automatically reroute to
    `load_with_adapter(base, adapter)`, reading
    adapter_config.json.base_model_name_or_path as the base. This way even if
    upstream (run_eval kind=="model" / old CLI misuse) feeds an adapter directory,
    it no longer crashes with "Unrecognized model".
    """
    model_path = os.path.expanduser(model_path)

    # Defensive: mistakenly passed a LoRA adapter -> reroute to base + PeftModel
    if _looks_like_lora_adapter(model_path):
        _acfg = os.path.join(model_path, "adapter_config.json")
        _base = None
        try:
            with open(_acfg, encoding="utf-8") as _f:
                _base = json.load(_f).get("base_model_name_or_path")
        except Exception:
            _base = None
        if _base and os.path.isdir(os.path.expanduser(_base)):
            print(
                f"[load_full_model] detected LoRA adapter dir, "
                f"routing to load_with_adapter(base={_base}, adapter={model_path})",
                flush=True,
            )
            return load_with_adapter(_base, model_path)
        # Fallback: adapter has no base_model_name_or_path, let the original
        # AutoModel error surface

    tok = AutoTokenizer.from_pretrained(model_path)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        device_map="auto",
        torch_dtype=torch.float16,
    )
    model.eval()
    return tok, model


@torch.no_grad()
def gen(model, tok, prompt: str, max_new: int = 80,
        no_repeat_ngram_size: int = 4,
        repetition_penalty: float = 1.20,
        temperature: float = 0.7,
        top_p: float = 0.92) -> str:
    """Inference: n-gram blocking (avoid repetition) + enhanced repetition_penalty
    + a steadier temperature.

    Recipe v3 (inference optimizations):
      - no_repeat_ngram_size=4: no repeated 4-grams (avoids "she said... she said..." loops)
      - repetition_penalty=1.20: stronger than Recipe v1/v2 (1.15), reduces repetition
      - temperature=0.7: slightly lower than v1/v2 (0.8), more deterministic
      - top_p=0.92: slightly wider, preserves diversity

    Follows the model's device rather than hardcoding cuda (CPU smoke tests on
    the sandbox must also work; GPU inference works as before).
    """
    try:
        _dev = next(model.parameters()).device
    except Exception:
        _dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    inputs = tok(prompt, return_tensors='pt').to(_dev)
    out = model.generate(
        **inputs, max_new_tokens=max_new,
        do_sample=True, temperature=temperature, top_p=top_p,
        repetition_penalty=repetition_penalty,
        no_repeat_ngram_size=no_repeat_ngram_size,
        pad_token_id=tok.eos_token_id,
    )
    text = tok.decode(out[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
    return text.strip()


# Evaluation prompt bank — functional Chinese evaluation corpus (kept as-is;
# prompts are the measured inputs, translating them would change eval results).
PROMPT_BANK = {
    'narrative': [
        '那天傍晚下着小雨，我独自走在回家的路上，',
        '她转过身，眼角带着泪痕，',
        '推开那扇沉重的木门，尘封多年的记忆涌上心头，',
        '火车穿过隧道，车厢里只剩下我和他两个人，',
        '远处的山峦被晚霞染成了金红色，',
        '雨后的街道散发着泥土的清香，',
        '他最后一次回头看她，',
        '我站在十字路口，不知道该往哪边走，',
    ],
    'description': [
        '她轻轻的推开门，看到桌上的信，',
        '房间里弥漫着淡淡的咖啡香，',
        '那本旧书的封面已经泛黄，',
        '窗外的梧桐树叶开始变黄了，',
        '他的手指修长而有力，',
        '花瓶里的玫瑰已经枯萎了，',
        '古老的钟摆一下一下地晃动着，',
        '海风吹过，带着咸腥的味道，',
    ],
    'dialogue': [
        '他说：',
        '她沉默了很久，然后低声说：',
        '"你为什么骗我？"她问，',
        '老人抬起头，缓缓开口：',
        '"我不知道该怎么办。"他低声说，',
        '妈妈从厨房走出来，问道：',
        '"我们还能回到从前吗？"',
        '电话那头传来熟悉的声音：',
    ],
    'scene': [
        '清晨的咖啡店里，只有几个人，',
        '深夜的街道空无一人，',
        '节日的广场上人山人海，',
        '图书馆里静悄悄的，',
        '雨夜的公交站台，',
        '山间的清晨，云雾缭绕，',
        '火车站的候车大厅，',
        '老城区的巷子里，',
    ],
    'emotion': [
        '母亲站在门口等我回来，',
        '看到那张泛黄的照片，他的眼眶湿润了，',
        '分别的那一刻终于到来，',
        '她紧紧握住他的手不愿松开，',
        '听到这个消息，他整个人都僵住了，',
        '孩子的笑声从远处传来，',
        '多年以后他再次踏上这片土地，',
        '父亲没有说话，只是轻轻拍了拍我的肩膀，',
    ],
    'question': [
        '中国的乡村跟城市最大的不同是什么？',
        '什么样的人最值得尊敬？',
        '为什么人们总是怀念过去？',
        '什么是真正的幸福？',
        '请你描述一下家乡的四季。',
        '如果你能回到过去，你会做什么？',
        '请写一段关于时间流逝的文字。',
        '谈谈你对孤独的理解。',
    ],
}


def run_eval(model_specs: dict, base_path: str, output_path: str) -> dict:
    """Run multi-model comparison. model_specs: {label: None | ('adapter', path) | ('model', path) | str (legacy)}"""
    results = {}
    for label, spec in model_specs.items():
        results[label] = {}
        print(f"[eval] {label} loading...", flush=True)
        if spec is None:
            tok, model = load_base(base_path)
        elif isinstance(spec, tuple) and len(spec) == 2:
            kind, path = spec
            if kind == "adapter":
                tok, model = load_with_adapter(base_path, path)
            elif kind == "model":
                tok, model = load_full_model(path)
            else:
                raise ValueError(f"unknown kind: {kind}")
        else:
            # legacy: treat directly as an adapter path
            tok, model = load_with_adapter(base_path, spec)
        for cat, prompts in PROMPT_BANK.items():
            results[label][cat] = {}
            print(f"[eval] {label} {cat} ({len(prompts)} prompts)", flush=True)
            for i, p in enumerate(prompts):
                if i % 4 == 0:
                    print(f"  [{i}/{len(prompts)}] {p[:30]}...", flush=True)
                try:
                    txt = gen(model, tok, p)
                    row = {
                        'prompt': p,
                        'output': txt,
                        'drift': topic_drift_score(txt),
                        'narrative': narrative_score(txt),
                    }
                    # Short-drama L1 metrics (hook_strength etc, real metrics)
                    if drama_l1_eval is not None:
                        row['drama_metrics'] = drama_l1_eval(txt)
                    results[label][cat][i] = row
                except Exception as e:
                    results[label][cat][i] = {'prompt': p, 'output': f'[ERR: {e}]',
                                              'drift': -1, 'narrative': 0}
        del model
        torch.cuda.empty_cache()

    # Save
    out = {
        'models': model_specs,
        'base_path': base_path,
        'time': time.strftime('%Y-%m-%d %H:%M:%S'),
        'results': results,
    }
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"[eval] Saved {output_path}")

    # Summary
    print('\n=== Summary ===')
    print(f"{'category':<12}", end='')
    for label in model_specs:
        print(f" {label:>15}", end='')
    print()
    for cat in PROMPT_BANK:
        print(f"{cat:<12}", end='')
        for label in model_specs:
            ds = [results[label][cat][i]['drift']
                  for i in range(len(PROMPT_BANK[cat]))]
            ds = [d for d in ds if d >= 0]
            ns = [results[label][cat][i]['narrative']
                  for i in range(len(PROMPT_BANK[cat]))]
            avg_d = sum(ds) / max(len(ds), 1)
            avg_n = sum(ns) / max(len(ns), 1)
            print(f" drift={avg_d:.1f} narr={avg_n:.1f}".rjust(15), end='')
        print()

    return out


def main():
    """CLI entry: parse args and run the multi-model comparison."""
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', default=DEFAULT_BASE)
    ap.add_argument('--adapter', action='append', default=[],
                    help='adapter path (repeatable)')
    ap.add_argument('--adapter-name', action='append', default=[],
                    help='adapter display name')
    ap.add_argument('--model-path', action='append', default=[],
                    help='full model path (full_ft), skips peft wrap')
    ap.add_argument('--model-name', action='append', default=[],
                    help='display name for --model-path')
    ap.add_argument('--output', default='/tmp/evaluate_result.json')
    args = ap.parse_args()

    model_specs = {'base': None}
    if args.adapter:
        names = args.adapter_name if args.adapter_name \
            else [f'adapter{i}' for i in range(len(args.adapter))]
        for name, path in zip(names, args.adapter):
            model_specs[name] = ('adapter', os.path.expanduser(path))
    if args.model_path:
        names = args.model_name if args.model_name \
            else [f'model{i}' for i in range(len(args.model_path))]
        for name, path in zip(names, args.model_path):
            model_specs[name] = ('model', os.path.expanduser(path))

    print(f"[evaluate] base={args.base}")
    print(f"[evaluate] models={list(model_specs.keys())}")
    run_eval(model_specs, args.base, args.output)


if __name__ == '__main__':
    main()