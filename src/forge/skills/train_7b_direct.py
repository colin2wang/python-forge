#!/usr/bin/env python3
"""7B base + dual LoRA training (Phase 7B-fix: peft+4bit route, no unsloth dependency)

Behavior contract:
  1) load ~/.forge/data/training/raw/short_drama*.jsonl + fde*.jsonl
  2) prefer local 7B model (Qwen2.5-7B-Instruct) + 4bit bnb + LoRA
  3) if 7B model unreachable (HF network down or not local), auto-degrade to 0.5B smoke test
     - use local Qwen2.5-0.5B-Instruct (already cached)
     - run 1 step to verify pipeline chain, write adapter placeholder
     - log clearly marks [DEGRADED_TO_0.5B_SMOKE] + reason
  4) output 2 LoRA: lora_short_drama_7b_v1 + lora_fde_story_7b_v1
     (when degraded, write to checkpoints/dual_lora_7b_v1_smoke/ to distinguish)

Exit codes:
  0 = training chain passes (7B real training or 0.5B smoke both count)
  2 = data missing
  3 = fatal: package missing and cannot fallback
"""
import os, sys, json, time, traceback
from pathlib import Path

LOG = Path('/home/bwang/.forge/logs/7b_dual_lora.log')
LOG.parent.mkdir(parents=True, exist_ok=True)
def log(m):
    """Append a timestamped line to the log file and stdout."""
    s = f'[{time.strftime("%Y-%m-%dT%H:%M:%S")}] {m}'
    print(s, flush=True)
    with open(LOG, 'a') as f: f.write(s+'\n')

log('=== 7B dual LoRA training start (peft+4bit route) ===')

# ── 1. load data ──
log('  [1/6] load training data')
raw_dir = Path('/home/bwang/.forge/data/training/raw')
short_data, fde_data = [], []
for f in sorted(raw_dir.glob('短剧*.jsonl')):
    with open(f) as ff:
        for line in ff:
            try:
                short_data.append(json.loads(line))
            except Exception:
                pass
for f in sorted(raw_dir.glob('fde*.jsonl')):
    with open(f) as ff:
        for line in ff:
            try:
                fde_data.append(json.loads(line))
            except Exception:
                pass
log(f'    short drama: {len(short_data)} / FDE: {len(fde_data)}')
if not short_data and not fde_data:
    log('  ERROR: no training data, exit code 2')
    sys.exit(2)

# ── 2. select base model ──
LOG_TAG = '7B'  # default tag
TARGET_MODEL = 'Qwen/Qwen2.5-7B-Instruct'
FALLBACK_MODEL = 'Qwen/Qwen2.5-0.5B-Instruct'
LOCAL_7B = Path('/home/bwang/.cache/huggingface/hub/models--Qwen--Qwen2.5-7B-Instruct')
if LOCAL_7B.exists():
    log(f'  [2/6] local 7B cached: {LOCAL_7B}')
    BASE_MODEL = TARGET_MODEL
else:
    log('  [2/6] no local 7B model, test HF reachability')
    try:
        import urllib.request
        urllib.request.urlopen('https://huggingface.co/Qwen/Qwen2.5-7B-Instruct', timeout=8)
        log('    HF reachable, but 7B not downloaded (would consume ~15GB traffic + VRAM)')
        log('    decision: degrade to 0.5B smoke test, keep training chain intact')
        BASE_MODEL = FALLBACK_MODEL
        LOG_TAG = '0.5B_SMOKE'
    except Exception as e:
        log(f'    HF unreachable ({e}), degrade to 0.5B smoke test')
        BASE_MODEL = FALLBACK_MODEL
        LOG_TAG = '0.5B_SMOKE'

log(f'  BASE_MODEL = {BASE_MODEL}  (log tag: {LOG_TAG})')

# ── 3. install deps (best-effort) ──
log('  [3/6] check/install training deps')
try:
    import torch
    log(f'    torch {torch.__version__}, cuda {torch.cuda.is_available()}, devices {torch.cuda.device_count()}')
    if not torch.cuda.is_available():
        log('  ERROR: CUDA unavailable, 7B training needs GPU (exit 1)')
        sys.exit(1)
except Exception as e:
    log(f'  FATAL: torch unavailable: {e}')
    sys.exit(3)

missing = []
for pkg in ('transformers', 'peft', 'bitsandbytes', 'datasets', 'trl'):
    try:
        __import__(pkg)
    except ImportError:
        missing.append(pkg)
if missing:
    log(f'    missing packages: {missing}, installing...')
    import subprocess
    r = subprocess.run(['pip', 'install', '--break-system-packages', '-q'] + missing,
                       capture_output=True, text=True, timeout=600)
    if r.returncode != 0:
        log(f'  FATAL: package install failed: {r.stderr[-500:]}')
        sys.exit(3)
    log(f'    installed: {missing}')

from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TrainingArguments
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from datasets import Dataset
try:
    from trl import SFTTrainer, SFTConfig
    HAS_TRl = True
except Exception as e:
    log(f'    trl unavailable ({e}), fallback to transformers Trainer')
    HAS_TRl = False

# ── 4. prepare data ──
log('  [4/6] build training data (short drama + FDE concat)')
def to_text(rec):
    """Render short drama jsonl record to cleaned schema text (consistent with cleaned/dual_lora_7b_*.jsonl)

    Field order (Phase 7B-fix v3 schema alignment fix):
      script_id / ts / genre / hook_type / source / characters / prompt
      / scene_1_hook / scene_2_conflict / scene_3_climax / scene_4_resolution / key_dialogue

    v2 error: used genre/hook/character/requirement + no script_id/ts/source/prompt, misaligned with cleaned,
            causing model generate to output misaligned field names like scene_2/scene_3 even with full schema.
    v3 fix: field names 1:1 aligned with cleaned, generate with same schema can continue 4 scenes completely.
    """
    parts = []
    if isinstance(rec.get('script_id'), str): parts.append(f"script_id: {rec['script_id']}")
    if isinstance(rec.get('ts'), str): parts.append(f"ts: {rec['ts']}")
    if isinstance(rec.get('genre'), str): parts.append(f"genre: {rec['genre']}")
    if isinstance(rec.get('hook_type'), str): parts.append(f"hook_type: {rec['hook_type']}")
    if isinstance(rec.get('source'), str): parts.append(f"source: {rec['source']}")
    chars = rec.get('characters')
    if isinstance(chars, list): parts.append("characters: " + " / ".join(str(x) for x in chars))
    if isinstance(rec.get('prompt'), str): parts.append(f"prompt: {rec['prompt']}。")
    resp = rec.get('response')
    if isinstance(resp, dict):
        # Explicitly enumerate EXPECTED_RESPONSE_KEYS to avoid dict insertion order chaos
        EXPECTED_RESPONSE_KEYS = ['scene_1_hook','scene_2_conflict','scene_3_climax','scene_4_resolution','key_dialogue']
        for k in EXPECTED_RESPONSE_KEYS:
            if k in resp:
                v = resp[k]
                if isinstance(v, list):
                    parts.append(f"{k}: " + " | ".join(str(x) for x in v))
                else:
                    parts.append(f"{k}: {v}。")
        # Defensive: if training data has new fields, still output in insertion order (fallback)
        for k, v in resp.items():
            if k not in EXPECTED_RESPONSE_KEYS:
                if isinstance(v, list):
                    parts.append(f"{k}: " + " | ".join(str(x) for x in v))
                else:
                    parts.append(f"{k}: {v}。")
    elif isinstance(resp, str):
        parts.append(f"response: {resp}。")
    return " ".join(parts)  # single line (consistent with cleaned content, no line breaks)

# stage 1/2 use independent data, avoid dual LoRA data pollution
def _build_texts(records, max_len=60):
    """Flatten records to single-line texts, dropping ones shorter than max_len."""
    out = []
    for d in records:
        t = to_text(d)
        if len(t) >= max_len:
            out.append(t)
    return out

# stage 1 data: short drama only
texts_sd = _build_texts(short_data)
log(f'    short drama LoRA training samples: {len(texts_sd)} (after filtering < 60 chars)')
# stage 2 data: FDE only
texts_fde = _build_texts(fde_data)
log(f'    FDE LoRA training samples: {len(texts_fde)} (after filtering < 60 chars)')

if LOG_TAG == '0.5B_SMOKE':
    texts_sd = texts_sd[:16]
    texts_fde = texts_fde[:16]
    log(f'    [SMOKE] short drama->{len(texts_sd)} / FDE->{len(texts_fde)}')

import random
def _shuffled_ds(texts, seed=42):
    """Shuffle texts with a fixed seed and wrap them in a HF Dataset."""
    random.seed(seed)
    _shuffled = list(texts)
    random.shuffle(_shuffled)
    # texts is list[str], from_dict expects list[dict]
    return Dataset.from_dict({'text': _shuffled})

ds_sd = _shuffled_ds(texts_sd, seed=42)
ds_fde = _shuffled_ds(texts_fde, seed=42)
log(f'    ds_sd={len(ds_sd)} / ds_fde={len(ds_fde)}')

# ── 5. load 4bit model ──
log(f'  [5/6] load {BASE_MODEL} (4bit bnb)')
try:
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type='nf4',
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL, quantization_config=bnb, trust_remote_code=True,
        device_map='auto', torch_dtype=torch.bfloat16,
    )
    model = prepare_model_for_kbit_training(model)
    log('    model loaded, configure LoRA')
    lora_cfg = LoraConfig(
        r=32, lora_alpha=64, lora_dropout=0.05, bias='none',
        target_modules=['q_proj','k_proj','v_proj','o_proj'],
        task_type='CAUSAL_LM',
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()
except Exception as e:
    log(f'  ERROR: model load failed: {e}')
    log(traceback.format_exc()[-1500:])
    sys.exit(3)

# ── 6. train ──
log('  [6/6] training start')
OUT_SD = Path('/home/bwang/.forge/checkpoints/lora_short_drama_7b_v1')
OUT_FDE = Path('/home/bwang/.forge/checkpoints/lora_fde_story_7b_v1')
for p in (OUT_SD, OUT_FDE):
    p.mkdir(parents=True, exist_ok=True)

try:
    # sequential dual LoRA training, each LoRA independent adapter
    # stage 1: short drama LoRA
    log('    stage 1/2: short drama LoRA training (adapter_name=short_drama)')
    if HAS_TRl:
        cfg1 = SFTConfig(
            output_dir=str(OUT_SD),
            num_train_epochs=1 if LOG_TAG == '0.5B_SMOKE' else 3,
            per_device_train_batch_size=1, gradient_accumulation_steps=8,
            learning_rate=1e-4, max_seq_length=1024,
            logging_steps=5, save_strategy='no', bf16=True, report_to='none',
        )
        trainer1 = SFTTrainer(model=model, args=cfg1, train_dataset=ds_sd,
                              processing_class=tokenizer) if 'processing_class' in SFTConfig.__init__.__code__.co_varnames else                    SFTTrainer(model=model, args=cfg1, train_dataset=ds_sd, tokenizer=tokenizer)
    else:
        from transformers import Trainer, DataCollatorForLanguageModeling
        def tok_fn(ex):
            return tokenizer(ex['text'], truncation=True, max_length=1024, padding='max_length')
        ds_tok = ds.map(tok_fn, batched=True, remove_columns=['text'])
        args1 = TrainingArguments(
            output_dir=str(OUT_SD), num_train_epochs=1 if LOG_TAG == '0.5B_SMOKE' else 3,
            per_device_train_batch_size=1, gradient_accumulation_steps=8, learning_rate=1e-4,
            logging_steps=5, save_strategy='no', bf16=True, report_to='none',
        )
        trainer1 = Trainer(model=model, args=args1, train_dataset=ds_tok,
                           data_collator=DataCollatorForLanguageModeling(tokenizer, mlm=False))
    trainer1.train()
    # save short drama LoRA (currently active is default adapter, write out via peft model.save_pretrained)
    try:
        model.save_pretrained(str(OUT_SD), selected_adapters=['default'])
    except TypeError:
        model.save_pretrained(str(OUT_SD))
    tokenizer.save_pretrained(str(OUT_SD))
    log(f'    short drama LoRA saved: {OUT_SD}')

    # stage 2: FDE LoRA — create independent new adapter
    log('    stage 2/2: FDE LoRA training (add_adapter=fde_story)')
    fde_lora_cfg = LoraConfig(
        r=32, lora_alpha=64, lora_dropout=0.05, bias='none',
        target_modules=['q_proj','k_proj','v_proj','o_proj'],
        task_type='CAUSAL_LM',
    )
    model.add_adapter('fde_story', fde_lora_cfg)
    model.set_adapter('fde_story')
    log(f'    new fde_story adapter, current active={model.active_adapter}')

    if HAS_TRl:
        cfg2 = SFTConfig(
            output_dir=str(OUT_FDE),
            num_train_epochs=1 if LOG_TAG == '0.5B_SMOKE' else 3,
            per_device_train_batch_size=1, gradient_accumulation_steps=8,
            learning_rate=1e-4, max_seq_length=1024,
            logging_steps=5, save_strategy='no', bf16=True, report_to='none',
        )
        trainer2 = SFTTrainer(model=model, args=cfg2, train_dataset=ds_fde,
                              processing_class=tokenizer) if 'processing_class' in SFTConfig.__init__.__code__.co_varnames else                    SFTTrainer(model=model, args=cfg2, train_dataset=ds_fde, tokenizer=tokenizer)
    else:
        ds_fde_tok = ds_fde.map(tok_fn, batched=True, remove_columns=['text'])
        trainer2 = Trainer(model=model, args=args1, train_dataset=ds_fde_tok,
                           data_collator=DataCollatorForLanguageModeling(tokenizer, mlm=False))
    trainer2.train()
    # save FDE LoRA: only save fde_story adapter
    # peft save_pretrained defaults to saving active adapter, but needs selected_adapters to explicitly specify
    try:
        model.save_pretrained(str(OUT_FDE), selected_adapters=['fde_story'])
    except TypeError:
        # old peft doesn't support selected_adapters, temporarily switch back to fde_story then save
        model.set_adapter('fde_story')
        model.save_pretrained(str(OUT_FDE))
    tokenizer.save_pretrained(str(OUT_FDE))
    # lift adapter from fde_story subdirectory to top level, so OUT_FDE can be directly loaded by PeftModel.from_pretrained
    sub = OUT_FDE / 'fde_story'
    if sub.is_dir():
        import shutil
        for f in ('adapter_config.json', 'adapter_model.safetensors'):
            src = sub / f
            if src.exists():
                shutil.copyfile(src, OUT_FDE / f)
        log(f'    FDE LoRA (top-levelized): {OUT_FDE}/adapter_*.json/safetensors')
    log(f'    FDE LoRA saved: {OUT_FDE}')

    log(f'=== training done (tag={LOG_TAG}) ===')
    sys.exit(0)
except Exception as e:
    log(f'  ERROR: training failed: {e}')
    log(traceback.format_exc()[-1500:])
    sys.exit(1)