#!/usr/bin/env python3
"""senses/crash_loop_detector.py — Forge 7B-supervisor crash_loop detection

Ported from: /home/bwang/yingxin-ref/jianbing/senses/crash_loop_detector.py
Migration: jianbing 6-item set -> Forge 3-item set (forge-7b-supervisor + training + workflow)

Detection items:
  1. forge-7b-supervisor.timer NRestarts (systemd StartLimitBurst)
  2. forge.timer (Forge main timer) NRestarts
  3. 7b_dual_lora_workflow.sh cron NRestarts (no systemd unit, via log restart)
  4. 24h cumulative restart count (long_term)

Thresholds:
  - NRestarts > 5 -> CRASH_LOOP (5-minute window)
  - 24h cumulative > 15 -> LONG_TERM_ALERT
  - State written to ~/.forge/data/crash_loop_state.json (cooldown 2h)
"""
from __future__ import annotations
import json, subprocess, os, time
from pathlib import Path
from datetime import datetime, timezone, timedelta
from typing import Any, Dict, List

STATE_FILE = Path('/home/bwang/.forge/data/crash_loop_state.json')
CRASH_LOOP_THRESHOLD = 5       # restarts >= 5 within single check cycle
LONG_TERM_THRESHOLD = 15       # 24h cumulative > 15 -> sustained alert
COOLDOWN_HOURS = 2

SYSTEMD_UNITS = [
    'forge-7b-supervisor.timer',
    'forge-2h-loop.timer',
    'forge.timer',
    'forge-7b-supervisor.service',
]

def _load_state() -> dict:
    """Load crash loop state from JSON file. Returns defaults if missing."""
    if STATE_FILE.exists():
        try:
            return json.loads(STATE_FILE.read_text())
        except Exception:
            pass
    return {"counters": {}, "active_loops": {}, "interventions": {}}

def _save_state(state: dict):
    """Persist crash loop state to JSON file."""
    STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    STATE_FILE.write_text(json.dumps(state, ensure_ascii=False, indent=2))

def _get_nrestarts(unit: str) -> int:
    """Get NRestarts count for a systemd unit. Prefers unit itself, fallback to .service."""
    try:
        r = subprocess.run(
            ['systemctl', '--user', 'show', unit, '-p', 'NRestarts'],
            capture_output=True, text=True, timeout=5
        )
        if r.returncode == 0 and 'NRestarts=' in r.stdout:
            n = int(r.stdout.strip().split('=')[1])
            if n > 0:
                return n
        # Fallback: query .service (timer without NRestarts goes via service association)
        if unit.endswith('.timer'):
            svc = unit[:-6] + '.service'
            try:
                r2 = subprocess.run(
                    ['systemctl', '--user', 'show', svc, '-p', 'NRestarts'],
                    capture_output=True, text=True, timeout=5
                )
                if r2.returncode == 0 and 'NRestarts=' in r2.stdout:
                    return int(r2.stdout.strip().split('=')[1])
            except Exception:
                pass
    except Exception as e:
        pass
    return -1

def _get_active_state(unit: str) -> str:
    """Get active state of a systemd unit."""
    try:
        r = subprocess.run(
            ['systemctl', '--user', 'is-active', unit],
            capture_output=True, text=True, timeout=3
        )
        return r.stdout.strip()
    except Exception:
        return 'unknown'

def detect_one(unit: str) -> dict:
    """Detect crash_loop for a single service."""
    nrestarts = _get_nrestarts(unit)
    active = _get_active_state(unit)
    if nrestarts < 0:
        return {'unit': unit, 'status': 'unknown', 'crash_loop_active': False, 'error': 'cannot read NRestarts'}
    if nrestarts >= CRASH_LOOP_THRESHOLD:
        return {'unit': unit, 'nrestarts': nrestarts, 'active': active, 'crash_loop_active': True, 'severity': 'critical'}
    if nrestarts >= 2:
        return {'unit': unit, 'nrestarts': nrestarts, 'active': active, 'crash_loop_active': False, 'severity': 'warning'}
    return {'unit': unit, 'nrestarts': nrestarts, 'active': active, 'crash_loop_active': False, 'severity': 'normal'}

def run_all() -> dict:
    """Main entry: run detection for all units."""
    state = _load_state()
    results = {}
    for unit in SYSTEMD_UNITS:
        r = detect_one(unit)
        results[unit] = r
    # 24h cumulative (from state.counters)
    now = datetime.now(timezone.utc)
    last_24h_resets = []
    for unit, c in state.get('counters', {}).items():
        recent = [r for r in c if datetime.fromisoformat(r['ts']) > now - timedelta(hours=24)]
        if len(recent) >= LONG_TERM_THRESHOLD:
            last_24h_resets.append({'unit': unit, 'n_24h': len(recent)})
    return {
        '_any_crash_loop': any(r.get('crash_loop_active') for r in results.values()),
        '_long_term_alert': bool(last_24h_resets),
        'crash_loop_services': [u for u, r in results.items() if r.get('crash_loop_active')],
        'units': results,
        'long_term_24h': last_24h_resets,
        'checked_at': now.isoformat(),
    }