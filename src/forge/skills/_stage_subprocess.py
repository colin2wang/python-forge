"""skills/_stage_subprocess.py — Phase 4.2 stage-level subprocess isolation (architecture §F.2)

Purpose: isolate heavy stages (web_crawl / api_fetch) into subprocess, avoid polluting main agent process
     - network hang / OOM / parse timeout won't affect main loop
     - subprocess output written to json file, main process reads

Design:
  - run_isolated(stage_module_path, stage_name, **kwargs) -> dict
    calls subprocess to run stage_module.run(**kwargs)
    result written by subprocess to a result.json (StageResult) for main process to read
  - uses proc for timeout control (default 30min)
  - failure -> returns {ok: False, error: ...}
"""

from __future__ import annotations
import json
import os
import subprocess
import sys
import time
import logging
from typing import Any, Dict

logger = logging.getLogger("forge.skills._stage_subprocess")

# ── Which stages should be isolated (architecture §F.2) ──────────────────────
ISOLATED_STAGES = {"web_crawl", "api_fetch", "collect_mcp"}  # collect_mcp added to isolation (aligned with web_crawl/api_fetch)

# Default timeout (seconds)
DEFAULT_TIMEOUT_S = 1800  # 30 min

# subprocess output result file
def _result_path(stage_name: str) -> str:
    """Build result file path for a stage."""
    return f"/tmp/_stage_result_{stage_name}.json"


def run_isolated(stage_module_path: str, stage_name: str, *, fn_name: str = "run", **kwargs: Any) -> Dict[str, Any]:
    """Run specified stage.run(**kwargs) in subprocess

    Args:
        stage_module_path: module path (e.g. "skills.stages.crawl_stage")
        stage_name: which stage (used for result file naming)
        **kwargs: params passed to stage.run

    Returns:
        stage_result dict (read back from written json file)
        or {ok: False, error: ...} failure structure
    """
    timeout = kwargs.pop("_timeout_s", DEFAULT_TIMEOUT_S)
    result_path = _result_path(stage_name)

    if os.path.exists(result_path):
        os.remove(result_path)

    script = (
        "import sys, json\n"
        "p = json.loads(sys.stdin.read())\n"
        "sys.path.insert(0, '/home/bwang/.forge')\n"
        "import importlib\n"
        "mod = importlib.import_module(p['stage_module_path'])\n"
        "fn_name = p.get('fn_name', 'run')\n"
        "fn = getattr(mod, fn_name, None)\n"
        "if fn:\n"
        "    result = fn(**p['run_kwargs'])\n"
        "else:\n"
        "    result = {'ok': False, 'errors': [{'type': 'no_func', 'detail': p['stage_module_path']+'.'+fn_name}]}\n"
        "rp = p.get('result_path', '/tmp/_stage_result_unknown.json')\n"
        "with open(rp, 'w', encoding='utf-8') as f:\n"
        "    json.dump(result, f, ensure_ascii=False)\n"
    )
    payload = {"stage_module_path": stage_module_path, "run_kwargs": kwargs, "fn_name": fn_name, "result_path": result_path}
    payload_json = json.dumps(payload, ensure_ascii=False)
    cmd = [sys.executable, "-c", script]

    proc = subprocess.run(
        cmd,
        input=payload_json,
        capture_output=True,
        text=True,
        timeout=timeout,
        cwd=os.path.expanduser("~/.forge"),
    )

    if not os.path.exists(result_path):
        return {
            "ok": False,
            "stage": stage_name,
            "errors": [{"type": "subprocess_no_result",
                        "detail": (proc.stderr or "")[:500],
                        "recoverable": False}],
        }

    try:
        with open(result_path, encoding="utf-8") as f:
            result = json.load(f)
    except Exception as e:
        return {
            "ok": False,
            "stage": stage_name,
            "errors": [{"type": "result_read_failed",
                        "detail": f"{e}: {(proc.stderr or '')[:300]}",
                        "recoverable": False}],
        } if not False else {}
    finally:
        try: os.remove(result_path)
        except OSError: pass

    return result


def is_isolated(source_type: str) -> bool:
    """Check whether a source type should run in isolation."""
    return source_type in ISOLATED_STAGES