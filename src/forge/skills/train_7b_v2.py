#!/usr/bin/env python3
"""train_7b_v2.py — 7B real training v13
- hf-mirror.com mirror
- multiple retries (4-5GB safetensors unstable)
- 4bit NF4 (7B FP16 ~14GB exceeds 12GB, 4bit ~5GB OK)
- sequential dual LoRA
- write real 0.5B adapter without overwriting
"""
import os, sys, time, json
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
os.environ['HF_HUB_DOWNLOAD_TIMEOUT'] = '120'

import torch
from transformers import (
    AutoModelForCausalLM, AutoTokenizer,
    BitsAndBytesConfig, TrainingArguments,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from datasets import Dataset
try:
    from trl import SFTTrainer, SFTConfig
    import inspect
    HAS_TRl = True
except ImportError:
    HAS_TRl = False

LOG = '/home/bwang/.forge/logs/7b_v2.log'
TS = time.strftime('%Y%m%d_%H%M%S')

def log(m):
    """Append a timestamped line to the log file and stdout."""
    s = f'[{time.strftime("%Y-%m-%dT%H:%M:%S")}] {m}'
    print(s, flush=True)
    with open(LOG, 'a') as f: f.write(s + '\n')

log(f'=== 7B real training v13 start {TS} (hf-mirror + 4bit + sequential dual LoRA) ===')

# 1. pull 7B (5 retries)
log('[1/5] download Qwen2.5-7B-Instruct (hf-mirror, 5 retries)')
from huggingface_hub import snapshot_download
BASE_PATH = None
for attempt in range(5):
    try:
        log(f'  attempt {attempt+1}/5 ...')
        t0 = time.time()
        BASE_PATH = snapshot_download(
            repo_id='Qwen/Qwen2.5-7B-Instruct',
            cache_dir='/home/bwang/.forge/.cache/huggingface/hub',
            allow_patterns=['*.safetensors', '*.json', '*.txt', 'tokenizer*'],
            max_workers=1,
            etag_timeout=60,
        )
        log(f'  OK in {time.time()-t0:.0f}s: {BASE_PATH}')
        break
    except Exception as e:
        log(f'  FAIL attempt {attempt+1}: {e}')
        time.sleep(10)
if not BASE_PATH:
    log('  FATAL: 5 retries failed, use user pre-downloaded model or 7B path')
    sys.exit(1)

# 2. data (same as before)
log('[2/5] load training data')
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

texts_sd = [to_text(d) for d in SHORT_DATA if len(to_text(d)) >= 60][:100]
texts_fde = [to_text(d) for d in FDE_DATA if len(to_text(d)) >= 60][:100]
log(f'  texts_sd={len(texts_sd)} / texts_fde={len(texts_fde)}')

import random
random.seed(42); random.shuffle(texts_sd)
random.seed(43); random.shuffle(texts_fde)
ds_sd = Dataset.from_dict({'text': texts_sd[:100]})
ds_fde = Dataset.from_dict({'text': texts_fde[:100]})

# 3. load 7B 4bit
log('[3/5] load 7B 4bit (NF4)')
bnb = BitsAndBytesConfig(
    load_in_4bit=True, bnb_4bit_quant_type='nf4',
    bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True,
)
tokenizer = AutoTokenizer.from_pretrained(BASE_PATH, trust_remote_code=True)
if tokenizer.pad_token is None: tokenizer.pad_token = tokenizer.eos_token
try:
    model = AutoModelForCausalLM.from_pretrained(
        BASE_PATH, quantization_config=bnb, trust_remote_code=True,
        device_map='auto', torch_dtype=torch.bfloat16,
    )
    log('  7B loaded (4bit NF4)')
except Exception as e:
    log(f'  FAIL load 7B: {e}')
    sys.exit(1)
model = prepare_model_for_kbit_training(model)

# 4. Sequential dual LoRA
log('[4/5] sequential dual LoRA')
lora_cfg = LoraConfig(
    r=32, lora_alpha=64, lora_dropout=0.05, bias='none',
    target_modules=['q_proj','k_proj','v_proj','o_proj'],
    task_type='CAUSAL_LM',
)

# stage 1: short drama
log('  stage 1/2: short drama LoRA training (default adapter)')
model = get_peft_model(model, lora_cfg)
if HAS_TRl:
    sft_cfg = (
        {'processing_class': tokenizer} if 'processing_class' in inspect.signature(SFTConfig).parameters
        else {'tokenizer': tokenizer}
    )
    cfg1 = SFTConfig(
        output_dir='/home/bwang/.forge/checkpoints/lora_short_drama_7b_v1',
        num_train_epochs=1, per_device_train_batch_size=1,
        gradient_accumulation_steps=8, learning_rate=1e-4,
        max_seq_length=1024, logging_steps=5, save_strategy='no',
        bf16=True, report_to='none', **sft_cfg,
    )
    trainer1 = SFTTrainer(model=model, args=cfg1, train_dataset=ds_sd)
else:
    from transformers import Trainer, DataCollatorForLanguageModeling
    def tok_fn(ex): return tokenizer(ex['text'], truncation=True, max_length=512, padding='max_length')
    ds_tok = ds_sd.map(tok_fn, batched=True, remove_columns=['text'])
    args1 = TrainingArguments(
        output_dir='/home/bwang/.forge/checkpoints/lora_short_drama_7b_v1',
        num_train_epochs=1, per_device_train_batch_size=1,
        gradient_accumulation_steps=8, learning_rate=1e-4,
        logging_steps=5, save_strategy='no', bf16=True, report_to='none',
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
        num_train_epochs=1, per_device_train_batch_size=1,
        gradient_accumulation_steps=8, learning_rate=1e-4,
        max_seq_length=1024, logging_steps=5, save_strategy='no',
        bf16=True, report_to='none', **sft_cfg,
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

# 5. evaluate
log('[5/5] evaluate + write PID')
import hashlib
SD_MD5 = hashlib.md5(open('/home/bwang/.forge/checkpoints/lora_short_drama_7b_v1/adapter_model.safetensors','rb').read()).hexdigest()[:8]
FDE_MD5 = hashlib.md5(open('/home/bwang/.forge/checkpoints/lora_fde_story_7b_v1/adapter_model.safetensors','rb').read()).hexdigest()[:8]
log(f'  short drama adapter MD5: {SD_MD5}')
log(f'  FDE  adapter MD5: {FDE_MD5}')
log(f'  independent: {SD_MD5 != FDE_MD5}')
log(f'  base model: {BASE_PATH}')
import subprocess as sp
sp.run(['bash', '-c', f'echo $$ > /home/bwang/.forge/training.pid'])
log(f'=== 7B real training v13 done ===')