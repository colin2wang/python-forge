"""mlflow artifact persistence helper.

Fix: 12 historical runs' artifact fs path all exists=False,
because HF Trainer `report_to="mlflow"` only logs metrics/params, never logs artifact files.
This module provides a minimal function to log a manifest marker file immediately after each
mlflow run starts, forcing mlflow to materialize the artifact_uri directory on disk.

Machine-difference configurability: this function does **not** hardcode any hostname/path,
fully detects from runtime (socket / os.uname / caller-passed kwargs). Works on any machine.

Design principles:
- don't change tracking logic (HF Trainer report_to="mlflow" untouched, evaluate.py log_metric untouched)
- only supplement artifact persistence (log_artifact one JSON manifest)
- don't raise on error (silent skip when mlflow unavailable, don't block training)
"""
from __future__ import annotations

import json
import os
import socket
import subprocess
import tempfile
import time
from typing import Any, Dict, Optional

# Detect current hostname (no machine hardcoding)
def _detect_host() -> str:
    """Return current hostname, or 'unknown-host' on failure."""
    try:
        return socket.gethostname()
    except Exception:
        return "unknown-host"


def _detect_git_head(cwd: Optional[str] = None) -> Optional[str]:
    """Detect git HEAD, return None on failure (safe for non-git repo / no .git).

    cwd param can be explicitly passed; when not passed, detect in this order:
      1. env var FORGE_GIT_CWD (machine-difference configurability — injected at Forge plan time)
      2. os.path.expanduser("~/.forge") (this skill's default convention)
      3. os.getcwd() (fallback)
    Don't hardcode any machine-specific absolute path.
    """
    # Priority resolution: FORGE_GIT_CWD > expanduser("~/.forge") > os.getcwd()
    if cwd is None:
        cwd = os.environ.get("FORGE_GIT_CWD") or os.path.expanduser("~/.forge")
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=cwd, capture_output=True, text=True, timeout=3,
        )
        if out.returncode == 0:
            return out.stdout.strip()
    except Exception:
        pass
    return None


def log_mlflow_manifest(
    *,
    tag: str = "run_start",
    base_model: Optional[str] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> bool:
    """Log a manifest.json to artifacts/ in the current active mlflow run.

    Returns True means artifact persisted (and os.path.isdir(artifact_uri) is True).
    Returns False means mlflow unavailable / no active run / persistence failed — caller need not raise.

    Usage:
        import mlflow
        with mlflow.start_run(run_name="...") as run:
            log_mlflow_manifest(tag="train_start", base_model=plan["base_model"])
            # ... training / evaluation ...
    """
    try:
        import mlflow
        from mlflow.tracking import MlflowClient
    except ImportError:
        return False

    active = mlflow.active_run()
    if active is None:
        return False

    manifest: Dict[str, Any] = {
        "tag": tag,
        "ts": int(time.time()),
        "ts_iso": time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime()),
        "host": _detect_host(),
        "run_id": active.info.run_id,
        "experiment_id": active.info.experiment_id,
        "artifact_uri": active.info.artifact_uri,
    }
    if base_model:
        manifest["base_model"] = base_model
    head = _detect_git_head()
    if head:
        manifest["git_head"] = head
    if extra:
        manifest["extra"] = dict(extra)

    # Write temp file -> mlflow.log_artifact -> auto materialize artifact_uri directory
    fd, tmp = tempfile.mkstemp(prefix="mlflow_manifest_", suffix=".json", text=True)
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(manifest, f, ensure_ascii=False, indent=2)
        mlflow.log_artifact(tmp, artifact_path="diagnostics")
    finally:
        try:
            os.unlink(tmp)
        except OSError:
            pass

    # Persistence verification: artifact_uri directory must exist
    artifact_uri = active.info.artifact_uri
    return bool(artifact_uri and os.path.isdir(artifact_uri))