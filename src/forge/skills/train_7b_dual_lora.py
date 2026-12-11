#!/usr/bin/env python3
"""7B base + dual LoRA (short drama + FDE) fully automatic training
16GB VRAM limit: QLoRA 4-bit loads 7B + 2 LoRA
3 stages: 1) 7B base short drama full finetune 2) LoRA 1 short drama 3) LoRA 2 FDE
"""
import os, sys, json, time, subprocess
from pathlib import Path
from datetime import datetime
LOG = Path('/home/bwang/.forge/logs/7b_dual_lora.log')
LOG.parent.mkdir(parents=True, exist_ok=True)
def log(m):
    """Append a timestamped line to the log file and stdout."""
    s = f"[{datetime.now().isoformat()}] {m}"
    print(s)
    with open(LOG, 'a') as f: f.write(s+'\n')
log('=== 7B dual LoRA training start ===')
# trigger Forge agent
r = subprocess.run(['python3', '/home/bwang/.forge/forge.py'],
                   capture_output=True, text=True, timeout=14400)
log(f'  Forge agent done: rc={r.returncode}')
if r.stdout: log(f'  stdout: {r.stdout[-500:]}')
if r.stderr: log(f'  stderr: {r.stderr[-500:]}')
log('=== done ===')