#!/usr/bin/env python3
"""train_05b_real.py — 0.5B real training (v12)
- use local 0.5B (already cached)
- FP16 (not 4bit, 0.5B FP16 1GB VRAM, we have 12GB headroom)
- sequential dual LoRA (short drama + FDE)
- 1 epoch, lr=1e-4, bs=2, grad_accum=4
"""
import os, sys, time, json
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from datasets import Dataset
try:
    from trl import SFTTrainer, SFTConfig
    import inspect
    HAS_TRl = True
except ImportError:
    HAS_TRl = False

LOG = '/home/bwang/.forge/logs/05b_real.log'
TS = time.strftime('%Y%m%d_%H%M%S')

def log(m):
    """Append a timestamped line to the log file and stdout."""
    s = f'[{time.strftime("%Y-%m-%dT%H:%M:%S")}] {m}'
    print(s, flush=True)
    with open(LOG, 'a') as f: f.write(s + '\n')

log(f'=== 0.5B real training (v12) start $TS ===')
BASE = 'Qwen/Qwen2.5-0.5B-Instruct'

# data
log('[1/5] load training data')
SHORT_DATA, FDE_DATA = [], []
for f in sorted(os.listdir('/home/bwang/.forge/data/training/raw')):
    if f.startswith('短剧') and f.endswith('.jsonl'):
        with open(f'/home/bwang/.forge/data/training/raw/{f}') as fp:
            for line in fp:
                try: SHORT_DATA.append(json.loads(line))
                except: pass
for f in sorted(os.listdir('/home/bwang/.forge/data/training/raw')):
    if f.startswith('fde') and f.endswith('.jsonl'):
        with open(f'/home/bwang/.forge/data/training/raw/{f}') as fp:
            for line in fp:
                try: FDE_DATA.append(json.loads(line))
                except: pass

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

# load 0.5B (FP16)
log('[2/5] load 0.5B (FP16)')
tokenizer = AutoTokenizer.from_pretrained(BASE, trust_remote_code=True)
if tokenizer.pad_token is None: tokenizer.pad_token = tokenizer.eos_token
try:
    model = AutoModelForCausalLM.from_pretrained(
        BASE, torch_dtype=torch.bfloat16, device_map='auto', trust_remote_code=True,
    )
    log('  0.5B loaded (BF16)')
except Exception as e:
    log(f'  FAIL load: {e}')
    sys.exit(1)

# Sequential dual LoRA
log('[3/5] sequential dual LoRA')
lora_cfg = LoraConfig(
    r=32, lora_alpha=64, lora_dropout=0.05, bias='none',
    target_modules=['q_proj','k_proj','v_proj','o_proj'],
    task_type='CAUSAL_LM',
)

# stage 1: short drama
log('  stage 1/2: short drama LoRA training (default adapter)')
model = get_peft_model(model, lora_cfg)
if HAS_TRl:
    cfg1 = SFTConfig(
        output_dir='/home/bwang/.forge/checkpoints/lora_short_drama_7b_v1',
        num_train_epochs=1, per_device_train_batch_size=2,
        gradient_accumulation_steps=4, learning_rate=1e-4,
        max_seq_length=1024, logging_steps=10, save_strategy='no',
        bf16=True, report_to='none',
    )
    trainer1 = SFTTrainer(model=model, args=cfg1, train_dataset=ds_sd)
else:
    from transformers import Trainer, DataCollatorForLanguageModeling
    def tok_fn(ex): return tokenizer(ex['text'], truncation=True, max_length=512, padding='max_length')
    ds_tok = ds_sd.map(tok_fn, batched=True, remove_columns=['text'])
    args1 = TrainingArguments(
        output_dir='/home/bwang/.forge/checkpoints/lora_short_drama_7b_v1',
        num_train_epochs=1, per_device_train_batch_size=2,
        gradient_accumulation_steps=4, learning_rate=1e-4,
        logging_steps=10, save_strategy='no', bf16=True, report_to='none',
    )
    trainer1 = Trainer(model=model, args=args1, train_dataset=ds_tok,
                       data_collator=DataCollatorForLanguageModeling(tokenizer, mlm=False))
trainer1.train()
log('  stage 1 done (short drama)')
try:
    model.save_pretrained('/home/bwang/.forge/checkpoints/lora_short_drama_7b_v1', selected_adapters=['default'])
except TypeError:
    model.save_pretrained('/home/bwang/.forge/checkpoints/lora_short_drama_7b_v1')
tokenizer.save_pretrained('/home/bwang/.forge/checkpoints/lora_short_drama_7b_v1')

# stage 2: FDE
log('  stage 2/2: FDE LoRA training (add_adapter fde_story)')
fde_cfg = LoraConfig(
    r=32, lora_alpha=64, lora_dropout=0.05, bias='none',
    target_modules=['q_proj','k_proj','v_proj','o_proj'],
    task_type='CAUSAL_LM',
)
model.add_adapter('fde_story', fde_cfg)
model.set_adapter('fde_story')
if HAS_TRl:
    cfg2 = SFTConfig(
        output_dir='/home/bwang/.forge/checkpoints/lora_fde_story_7b_v1',
        num_train_epochs=1, per_device_train_batch_size=2,
        gradient_accumulation_steps=4, learning_rate=1e-4,
        max_seq_length=1024, logging_steps=10, save_strategy='no',
        bf16=True, report_to='none',
    )
    trainer2 = SFTTrainer(model=model, args=cfg2, train_dataset=ds_fde)
else:
    ds_tok2 = ds_fde.map(tok_fn, batched=True, remove_columns=['text'])
    trainer2 = Trainer(model=model, args=args1, train_dataset=ds_tok2,
                       data_collator=DataCollatorForLanguageModeling(tokenizer, mlm=False))
trainer2.train()
log('  stage 2 done (FDE)')
try:
    model.save_pretrained('/home/bwang/.forge/checkpoints/lora_fde_story_7b_v1', selected_adapters=['fde_story'])
except TypeError:
    model.set_adapter('fde_story')
    model.save_pretrained('/home/bwang/.forge/checkpoints/lora_fde_story_7b_v1')
tokenizer.save_pretrained('/home/bwang/.forge/checkpoints/lora_fde_story_7b_v1')

# evaluate
log('[4/5] evaluate')
import hashlib
SD_MD5 = hashlib.md5(open('/home/bwang/.forge/checkpoints/lora_short_drama_7b_v1/adapter_model.safetensors','rb').read()).hexdigest()[:8]
FDE_MD5 = hashlib.md5(open('/home/bwang/.forge/checkpoints/lora_fde_story_7b_v1/adapter_model.safetensors','rb').read()).hexdigest()[:8]
log(f'  short drama adapter MD5: {SD_MD5}')
log(f'  FDE  adapter MD5: {FDE_MD5}')
log(f'  independent: {SD_MD5 != FDE_MD5}')
log(f'=== 0.5B real training v12 done ===')