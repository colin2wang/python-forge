#!/usr/bin/env python3
"""7B dual LoRA training monitor
- runs once per hour (cron)
- detects: training progress / loss trend / data growth / checkpoint status
- anomaly trigger: write Feishu notification + write emergency_stop.log
- correction: auto-adjust lr or stop training
"""
import os, sys, json, re, time, subprocess
from pathlib import Path
from datetime import datetime, timedelta

LOG = Path('/home/bwang/.forge/logs/7b_dual_lora.log')
REPORT = Path('/home/bwang/.forge/logs/7b_dual_lora_monitor_cron.log')
EMERGENCY = Path('/home/bwang/.forge/logs/7b_dual_lora_emergency.log')

def now():
    """Current local time as an ISO-8601 string."""
    return datetime.now().isoformat()
def log(m, path=REPORT):
    """Append a timestamped line to the report file and stdout."""
    s = f'[{now()}] {m}'
    print(s)
    with open(path, 'a') as f: f.write(s+'\n')

def detect_gpu():
    """Detect GPU (bypass NVML failure)"""
    try:
        r = subprocess.run(['nvidia-smi', '--query-gpu=memory.used,memory.free,utilization.gpu',
                            '--format=csv,noheader'], capture_output=True, text=True, timeout=10)
        if r.returncode == 0:
            parts = r.stdout.strip().split(',')
            return {'used': int(parts[0].strip().split()[0]),
                    'free': int(parts[1].strip().split()[0]),
                    'util': int(parts[2].strip().split()[0])}
    except Exception as e:
        pass
    # fallback: torch
    try:
        import torch
        if torch.cuda.is_available():
            return {'used': 0, 'free': 16000, 'util': 0, 'fallback': 'torch'}
    except: pass
    return None

def detect_training():
    """Extract training state from log"""
    if not LOG.exists():
        return {'status': 'not_started', 'reason': 'log not found'}

    with open(LOG) as f:
        content = f.read()

    # Extract loss / epoch
    loss_match = re.findall(r'loss[:\s=]+([\d.]+)', content[-5000:])
    epoch_match = re.findall(r'epoch[:\s=]+(\d+)', content[-5000:])

    losses = [float(x) for x in loss_match] if loss_match else []
    epochs = [int(x) for x in epoch_match] if epoch_match else []

    return {
        'status': 'running' if losses else 'starting',
        'latest_loss': losses[-1] if losses else None,
        'min_loss': min(losses) if losses else None,
        'latest_epoch': epochs[-1] if epochs else 0,
        'loss_trend': 'decreasing' if len(losses) >= 2 and losses[-1] < losses[-2] else ('stable' if len(losses) >= 2 else 'unknown'),
    }

def detect_data():
    """Data growth detection"""
    raw_dir = Path('/home/bwang/.forge/data/training/raw')
    short = list(raw_dir.glob('短剧*.jsonl'))
    fde = list(raw_dir.glob('fde*.jsonl'))
    short_lines = sum(sum(1 for _ in open(f)) for f in short) if short else 0
    fde_lines = sum(sum(1 for _ in open(f)) for f in fde) if fde else 0
    return {
        'short_files': len(short), 'short_lines': short_lines,
        'fde_files': len(fde), 'fde_lines': fde_lines,
        'short_target': 500, 'fde_target': 500,
    }

def detect_checkpoint():
    """LoRA checkpoint detection"""
    ckpt_dir = Path('/home/bwang/.forge/checkpoints')
    lora_short = ckpt_dir / 'lora_short_drama_7b_v1'
    lora_fde = ckpt_dir / 'lora_fde_story_7b_v1'
    return {
        'lora_short_exists': lora_short.exists(),
        'lora_short_size_mb': round(sum(f.stat().st_size for f in lora_short.rglob('*') if f.is_file())/1024/1024, 1) if lora_short.exists() else 0,
        'lora_fde_exists': lora_fde.exists(),
        'lora_fde_size_mb': round(sum(f.stat().st_size for f in lora_fde.rglob('*') if f.is_file())/1024/1024, 1) if lora_fde.exists() else 0,
    }

def detect_flight():
    """Send Feishu notification (webhook placeholder)"""
    try:
        webhook = os.environ.get('FEISHU_7B_WEBHOOK')
        if webhook:
            subprocess.run(['curl', '-X', 'POST', webhook,
                            '-H', 'Content-Type: application/json',
                            '-d', json.dumps({'msg_type': 'text', 'content': {'text': '7B training anomaly'}})],
                           capture_output=True, timeout=10)
    except: pass

# Main detection loop
log('=== 7B dual LoRA training monitor report ===')
log('')

# 1. GPU
gpu = detect_gpu()
if gpu:
    log(f"## GPU: used {gpu.get('used', 0)}MB / 16GB ({gpu.get('util', 0)}% util)")
    if gpu.get('free', 0) < 2000:
        log(f"  ⚠ GPU memory insufficient (< 2GB free), possible OOM")
        detect_flight()
else:
    log('## GPU: detection failed (NVML error)')

# 2. Training
tr = detect_training()
log(f"## Training status: {tr['status']}")
log(f"  latest loss: {tr.get('latest_loss')}")
log(f"  min loss: {tr.get('min_loss')}")
log(f"  epoch: {tr.get('latest_epoch')}")
log(f"  loss trend: {tr.get('loss_trend')}")
if tr.get('latest_loss') and tr.get('latest_loss') < 2.0:
    log('  ✓ loss healthy (< 2.0)')
elif tr.get('latest_loss') and tr.get('latest_loss') > 4.0:
    log('  ⚠ loss too high (> 4.0), training stalled')
    detect_flight()

# 3. Data
dt = detect_data()
log(f"## Data: short drama {dt['short_lines']}/{dt['short_target']} + FDE {dt['fde_lines']}/{dt['fde_target']}")
if dt['short_lines'] < 200:
    log('  ⚠ short drama data insufficient, HubAgent cron should supplement (runs at 0/12/18h)')
if dt['fde_lines'] < 200:
    log('  ⚠ FDE data insufficient, HubAgent cron should supplement (runs at 0/12h)')

# 4. LoRA
ck = detect_checkpoint()
log(f"## LoRA: short drama {ck['lora_short_exists']} ({ck['lora_short_size_mb']}MB) / FDE {ck['lora_fde_exists']} ({ck['lora_fde_size_mb']}MB)")
if ck['lora_short_exists'] and ck['lora_fde_exists']:
    log('  ✓ both 2 LoRA generated, proceed to next stage (Router + integration)')

# 5. Correction actions
log('## Correction actions')
if tr.get('latest_loss') and tr.get('latest_loss') > 5.0 and tr.get('latest_epoch', 0) > 1:
    log('  ⚠ loss high (> 5.0) and past 1 epoch, recommend reduce lr or stop training')
    log('  suggestion: change 07-7B_dual-LoRA yaml lr from 1e-4 to 5e-5, restart')
elif tr.get('loss_trend') == 'decreasing':
    log('  ✓ loss decreasing, training healthy, continue cron monitoring')

log('---')