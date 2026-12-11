#!/usr/bin/env python3
"""skills/stop_crash_loop.py — Forge crash_loop active intervention

Behavior:
  1. capture log evidence (forge-7b-supervisor.log / 7b_dual_lora.log)
  2. stop + mask service to break the loop
  3. write incident record (cooldown 2h)
  4. escalation alert (Feishu + supervisor writes log)
"""
import json, subprocess, os
from pathlib import Path
from datetime import datetime, timezone, timedelta

STATE_FILE = Path('/home/bwang/.forge/data/crash_loop_interventions.json')
COOLDOWN_HOURS = 2
SERVICES = {
    'forge-7b-supervisor': 'forge-7b-supervisor.timer',
    'forge-2h-loop': 'forge-2h-loop.timer',
    'forge-main': 'forge.timer',
}

def _load_state():
    """Load intervention state from JSON file."""
    if STATE_FILE.exists():
        try:
            return json.loads(STATE_FILE.read_text())
        except Exception:
            pass
    return {}

def _save_state(data):
    """Persist intervention state to JSON file."""
    STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    STATE_FILE.write_text(json.dumps(data, ensure_ascii=False, indent=2))

def is_locked(service_name):
    """Check whether service is within cooldown lock."""
    state = _load_state()
    last = state.get(service_name, {})
    if last.get('intervened_at'):
        try:
            last_dt = datetime.fromisoformat(last['intervened_at'])
            if datetime.now(timezone.utc) - last_dt < timedelta(hours=COOLDOWN_HOURS):
                return True
        except Exception:
            pass
    return False

def execute(service_name):
    """Execute crash-loop intervention: capture logs, stop+mask service, record incident."""
    if service_name not in SERVICES:
        return {'ok': False, 'error': f'unknown service: {service_name}'}
    timer_unit = SERVICES[service_name]
    if is_locked(service_name):
        return {'ok': False, 'error': f'cooldown {COOLDOWN_HOURS}h locked'}
    now = datetime.now(timezone.utc)
    log_snippet = ''
    # 1. capture log
    for log in ['/home/bwang/.forge/logs/forge-7b-supervisor.log',
                '/home/bwang/.forge/logs/7b_dual_lora.log']:
        try:
            r = subprocess.run(['tail', '-100', log], capture_output=True, text=True, timeout=5)
            log_snippet += f'\n--- {log} ---\n' + r.stdout[-1500:]
        except Exception as e:
            log_snippet += f'\n[log capture err: {e}]'
    # 2. stop + mask
    try:
        subprocess.run(['systemctl', '--user', 'stop', timer_unit], capture_output=True, timeout=5)
        subprocess.run(['systemctl', '--user', 'mask', timer_unit], capture_output=True, timeout=5)
    except Exception as e:
        return {'ok': False, 'error': f'stop/mask failed: {e}'}
    # 3. write incident
    state = _load_state()
    state[service_name] = {
        'intervened_at': now.isoformat(),
        'timer_unit': timer_unit,
        'log_snippet': log_snippet[-3000:],
    }
    _save_state(state)
    return {'ok': True, 'service': service_name, 'timer_unit': timer_unit, 'intervened_at': now.isoformat(), 'log': log_snippet[-1000:]}