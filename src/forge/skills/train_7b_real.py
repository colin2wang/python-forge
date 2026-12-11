#!/usr/bin/env python3
"""train_7b_real.py — 7B real training (v11)
- Pull Qwen2.5-7B-Instruct via hf-mirror.com mirror
- sequential dual LoRA (short drama + FDE)
- 1 epoch, lr=1e-4, bs=1, grad_accum=8
- write progress report to logs/7b_real.log
- PID preserved (no nohup, real foreground)
"""
import os, sys, time, json
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'  # key, HF unreachable fallback
os.environ['HF_HUB_ENABLE_HF_TRANSFER'] = '0'

import torch
from transformers import (
    AutoModelForCausalLM, AutoTokenizer,
    BitsAndBytesConfig, TrainingArguments,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from datasets import Dataset

LOG = '/home/bwang/.forge/logs/7b_real.log'
TS = time.strftime('%Y%m%d_%H%M%S')

def log(m):
    """Append a timestamped line to the log file and stdout."""
    s = f'[{time.strftime("%Y-%m-%dT%H:%M:%S")}] {m}'
    print(s, flush=True)
    with open(LOG, 'a') as f: f.write(s + '\n')

# 0. log start
log(f'=== 7B real training (v11) start $TS ===')

# 1. pull 7B (use hf-mirror)
log('[1/5] download Qwen2.5-7B-Instruct (hf-mirror.com mirror)')
try:
    from huggingface_hub import snapshot_download
    BASE_PATH = snapshot_download(
        repo_id='Qwen/Qwen2.5-7B-Instruct',
        cache_dir='/home/bwang/.cache/huggingface/hub',
        allow_patterns=['*.safetensors', '*.json', '*.txt', 'tokenizer*'],
        max_workers=4,
    )
    log(f'  BASE_PATH = {BASE_PATH}')
except Exception as e:
    log(f'  FAIL snapshot_download: {e}')
    sys.exit(1)

# 2. data (same as train_7b_direct, short drama + FDE)
log('[2/5] load training data')
SHORT_DATA, FDE_DATA = [], []
import re
for f in sorted(os.listdir('/home/bwang/.forge/data/training/raw')):
    path = f'/home/bwang/.forge/data/training/raw/{f}'
    if not f.startswith('短剧') or not f.endswith('.jsonl'): continue
    with open(path) as fp:
        for line in fp:
            try: SHORT_DATA.append(json.loads(line))
            except: pass
for f in sorted(os.listdir('/home/bwang/.forge/data/training/raw')):
    path = f'/home/bwang/.forge/data/training/raw/{f}'
    if not f.startswith('fde') or not f.endswith('.jsonl'): continue
    with open(path) as fp:
        for line in fp:
            try: FDE_DATA.append(json.loads(line))
            except: pass
log(f'  short_drama={len(SHORT_DATA)} / FDE={len(FDE_DATA)}')

def to_text(rec):
    """Convert a record to flat text for training."""
    parts = []
    for k in ('script_id','ts','genre','hook_type','source'):
        if k in rec: parts.append(f'{k}: {rec[k]}')
    chars = rec.get('characters', [])
    if chars: parts.append('characters: ' + ' / '.join(str(x) for x in chars))
    if 'prompt' in rec: parts.append(f'prompt: {rec["prompt"]}。')
    resp = rec.get('response', {})
    if isinstance(resp, dict):
        for k, v in resp.items():
            if isinstance(v, list):
                parts.append(f'{k}: ' + ' | '.join(str(x) for x in v))
            else:
                parts.append(f'{k}: {v}。')
    return ' '.join(parts)

texts_sd = [to_text(d) for d in SHORT_DATA if len(to_text(d)) >= 60][:200]
texts_fde = [to_text(d) for d in FDE_DATA if len(to_text(d)) >= 60][:200]
log(f'  texts_sd={len(texts_sd)} / texts_fde={len(texts_fde)}')

import random
random.seed(42); random.shuffle(texts_sd)
random.seed(43); random.shuffle(texts_fde)
ds_sd = Dataset.from_dict({'text': texts_sd[:200]})
ds_fde = Dataset.from_dict({'text': texts_fde[:200]})

# 3. load 4bit
log('[3/5] load 7B 4bit')
bnb = BitsAndBytesConfig(
    load_in_4bit=True, bnb_4bit_quant_type='nf4',
    bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True,
)
tokenizer = AutoTokenizer.from_pretrained(BASE_PATH, trust_remote_code=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

try:
    model = AutoModelForCausalLM.from_pretrained(
        BASE_PATH, quantization_config=bnb, trust_remote_code=True,
        device_map='auto', torch_dtype=torch.bfloat16,
    )
except Exception as e:
    log(f'  FAIL load 7B: {e}')
    sys.exit(1)
model = prepare_model_for_kbit_training(model)
log(f'  7B loaded (4bit)')

# 4. Sequential dual LoRA
log('[4/5] sequential dual LoRA')
lora_cfg = LoraConfig(
    r=32, lora_alpha=64, lora_dropout=0.05, bias='none',
    target_modules=['q_proj','k_proj','v_proj','o_proj'],
    task_type='CAUSAL_LM',
)
model = get_peft_model(model, lora_cfg)
log('  stage 1/2: short drama LoRA training (default adapter)')

# short drama stage
from trl import SFTTrainer, SFTConfig
import inspect
if 'processing_class' in inspect.signature(SFTConfig).parameters:
    sft_cfg_kwargs = {'processing_class': tokenizer}
else:
    sft_cfg_kwargs = {'tokenizer': tokenizer}
cfg1 = SFTConfig(
    output_dir='/home/bwang/.forge/checkpoints/lora_short_drama_7b_v1',
    num_train_epochs=1, per_device_train_batch_size=1,
    gradient_accumulation_steps=8, learning_rate=1e-4,
    max_seq_length=1024, logging_steps=20, save_strategy='no',
    bf16=True, report_to='none', **sft_cfg_kwargs,
)
trainer1 = SFTTrainer(model=model, args=cfg1, train_dataset=ds_sd)
trainer1.train()
log('  stage 1 done (short drama LoRA saved)')
model.save_pretrained('/home/bwang/.forge/checkpoints/lora_short_drama_7b_v1')
tokenizer.save_pretrained('/home/bwang/.forge/checkpoints/lora_short_drama_7b_v1')

# FDE stage
log('  stage 2/2: FDE LoRA training (add_adapter fde_story)')
fde_cfg = LoraConfig(
    r=32, lora_alpha=64, lora_dropout=0.05, bias='none',
    target_modules=['q_proj','k_proj','v_proj','o_proj'],
    task_type='CAUSAL_LM',
)
model.add_adapter('fde_story', fde_cfg)
model.set_adapter('fde_story')
cfg2 = SFTConfig(
    output_dir='/home/bwang/.forge/checkpoints/lora_fde_story_7b_v1',
    num_train_epochs=1, per_device_train_batch_size=1,
    gradient_accumulation_steps=8, learning_rate=1e-4,
    max_seq_length=1024, logging_steps=20, save_strategy='no',
    bf16=True, report_to='none', **sft_cfg_kwargs,
)
trainer2 = SFTTrainer(model=model, args=cfg2, train_dataset=ds_fde)
trainer2.train()
log('  stage 2 done (FDE LoRA saved)')
try:
    model.save_pretrained(
        '/home/bwang/.forge/checkpoints/lora_fde_story_7b_v1',
        selected_adapters=['fde_story'])
except TypeError:
    model.set_adapter('fde_story')
    model.save_pretrained('/home/bwang/.forge/checkpoints/lora_fde_story_7b_v1')
tokenizer.save_pretrained('/home/bwang/.forge/checkpoints/lora_fde_story_7b_v1')

# 5. evaluate + report
log('[5/5] evaluate')
import hashlib
SD_MD5 = hashlib.md5(open('/home/bwang/.forge/checkpoints/lora_short_drama_7b_v1/adapter_model.safetensors','rb').read()).hexdigest()[:8]
FDE_MD5 = hashlib.md5(open('/home/bwang/.forge/checkpoints/lora_fde_story_7b_v1/adapter_model.safetensors','rb').read()).hexdigest()[:8]
log(f'  short drama adapter MD5: {SD_MD5}')
log(f'  FDE  adapter MD5: {FDE_MD5}')
log(f'  independent: {SD_MD5 != FDE_MD5}')
log(f'=== 7B real training v11 done ===')