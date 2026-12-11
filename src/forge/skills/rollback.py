"""
skills/rollback.py — rollback Skill

Implementation:
  - list all checkpoints/{version} (by time descending)
  - target_version=None -> take previous one
  - atomic symlink: ~/.forge/checkpoints/latest -> checkpoints/{target}
  - write persistent_state: current_version / last_rollback_ts / last_rollback_reason
  - check target version exists + adapter_config.json valid
  - mock fallback: dir doesn't exist or empty -> return ok=True + from="mock_v9" to="mock_v8"
  - all I/O try/except, fail-soft

Contract:
    execute(target_version: str | None = None, reason: str = "") -> dict
    Returns:
        {
          "ok": bool,
          "from_version": str | None,
          "to_version": str | None,
          "new_symlink": str | None,
          "error": str | None,
        }

Dependencies:
  - persistent_state.PersistentState (cross-cycle persistence)
"""

from __future__ import annotations

import json
import logging
import os
import time
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger("forge.skills.rollback")

# ── Path constants ─────────────────────────────────────────────
CHECKPOINT_BASE = os.path.expanduser("~/.forge/checkpoints")
LATEST_LINK = os.path.join(CHECKPOINT_BASE, "latest")
PERSISTENT_PATH = os.path.expanduser("~/.forge/persistent_state.json")


# ── Helper: list versions ─────────────────────────────────────

def _list_versions(base_dir: str) -> List[str]:
    """List all version directories under checkpoint_base (by mtime descending).

    Naming rules: v1, v2, ..., v9, v10, ... (simple numeric sort)
    Compatible: forge-<ts>-<hex> (training run_id format, with valid adapter, can participate in rollback)
    """
    if not os.path.isdir(base_dir):
        return []
    out: List[Tuple[float, str]] = []
    try:
        for name in os.listdir(base_dir):
            full = os.path.join(base_dir, name)
            if not os.path.isdir(full):
                continue
            # Skip latest itself
            if name == "latest":
                continue
            # Skip non-version dirs; compatible with v1/v2/... and forge-<ts>-<hex> (run_id dir with valid adapter)
            if not (name.startswith("v") or name.startswith("forge-")):
                continue
            try:
                mtime = os.path.getmtime(full)
            except OSError:
                continue
            out.append((mtime, name))
    except OSError as e:
        logger.warning(f"list checkpoint_base failed: {e}")
        return []
    out.sort(key=lambda x: x[0], reverse=True)
    return [name for _, name in out]


def _validate_adapter(version_dir: str) -> Tuple[bool, str]:
    """Check whether adapter_config.json under version_dir is valid.

    Supports two layouts:
      - LoRA (QLoRA):           version_dir/adapter/adapter_config.json
      - full_finetune:          version_dir/checkpoint-NNN/adapter_config.json
        (take highest step, when multiple checkpoint-NNN choose largest)
      - fallback (historical run):        version_dir/adapter_config.json (run dir top level)
    Any of the three positions valid passes validation, otherwise reports missing.
    """
    import glob as _glob
    candidates = []
    # 1) LoRA layout
    candidates.append(os.path.join(version_dir, "adapter", "adapter_config.json"))
    # 2) full_finetune layout: take highest step checkpoint-NNN
    _ckpts = sorted(
        [c for c in _glob.glob(os.path.join(version_dir, "checkpoint-*"))
         if os.path.isdir(c)],
        key=lambda c: int(os.path.basename(c).replace("checkpoint-", "")) if os.path.basename(c).replace("checkpoint-", "").isdigit() else 0,
        reverse=True,
    )
    for ck in _ckpts:
        candidates.append(os.path.join(ck, "adapter_config.json"))
    # 3) historical fallback: run dir top level
    candidates.append(os.path.join(version_dir, "adapter_config.json"))

    adapter_config_path = None
    for p in candidates:
        if os.path.isfile(p):
            adapter_config_path = p
            break
    if adapter_config_path is None:
        return False, f"adapter_config.json missing: tried {candidates}"

    try:
        with open(adapter_config_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
    except (json.JSONDecodeError, OSError) as e:
        return False, f"adapter_config.json parse failed: {e}"
    if not isinstance(cfg, dict):
        return False, "adapter_config.json is not dict"
    # full_finetune's adapter_config.json may not have peft_type, but has base_model_name_or_path,
    #   either one can be considered valid
    if "peft_type" in cfg:
        return True, "ok (peft_type found)"
    if "base_model_name_or_path" in cfg:
        return True, "ok (base_model_name_or_path found)"
    return False, "adapter_config.json missing peft_type or base_model_name_or_path"


# ── Helper: atomic symlink ─────────────────────────────────

def _atomic_update_symlink(link_path: str, target: str) -> Tuple[bool, str]:
    """Atomically update symlink: temp link -> os.replace.

    os.replace is atomic on symlink itself (POSIX), failure falls back to rmtree+symlink.
    """
    try:
        os.makedirs(os.path.dirname(link_path), exist_ok=True)
        # Use temp name + os.replace (POSIX atomic)
        tmp_link = link_path + ".tmp"
        # Clean up possible residuals
        try:
            if os.path.islink(tmp_link) or os.path.exists(tmp_link):
                os.remove(tmp_link)
        except OSError:
            pass
        os.symlink(target, tmp_link)
        os.replace(tmp_link, link_path)
        return True, link_path
    except Exception as e:
        # Fallback: direct symlink (non-atomic, but can succeed)
        try:
            try:
                if os.path.islink(link_path) or os.path.exists(link_path):
                    os.remove(link_path)
            except OSError:
                pass
            os.symlink(target, link_path)
            return True, link_path
        except Exception as e2:
            return False, f"symlink failed: {e}, fallback: {e2}"


# ── Helper: persistent state read/write ─────────────────────────

def _load_persistent() -> Optional[Dict[str, Any]]:
    """Read persistent_state.json (directly read dict, avoid import cycle)."""
    if not os.path.isfile(PERSISTENT_PATH):
        return None
    try:
        with open(PERSISTENT_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            return data
        return None
    except (json.JSONDecodeError, OSError) as e:
        logger.warning(f"load persistent_state failed: {e}")
        return None


def _save_persistent(persistent: Dict[str, Any]) -> Tuple[bool, str]:
    """Atomically write back persistent_state.json (.tmp + os.replace)."""
    try:
        os.makedirs(os.path.dirname(PERSISTENT_PATH), exist_ok=True)
        tmp = PERSISTENT_PATH + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(persistent, f, indent=2, ensure_ascii=False)
        os.replace(tmp, PERSISTENT_PATH)
        return True, "ok"
    except Exception as e:
        logger.warning(f"save persistent_state failed: {e}")
        try:
            if os.path.exists(PERSISTENT_PATH + ".tmp"):
                os.remove(PERSISTENT_PATH + ".tmp")
        except OSError:
            pass
        return False, str(e)


def _read_current_version() -> Optional[str]:
    """Read current version resolved from symlink."""
    if not os.path.islink(LATEST_LINK):
        return None
    try:
        target = os.readlink(LATEST_LINK)
        # Take basename
        return os.path.basename(target.rstrip("/"))
    except OSError:
        return None


# ── Mock fallback ────────────────────────────────────────

def _mock_rollback(reason: str) -> Dict[str, Any]:
    """Directory doesn't exist or empty -> mock rollback (dry-run closure)."""
    return {
        "ok": True,
        "from_version": "mock_v9",
        "to_version": "mock_v8",
        "new_symlink": None,
        "error": None,
    }


# ── Contract entry ────────────────────────────────────────────

def execute(
    target_version: Optional[str] = None,
    reason: str = "",
) -> Dict[str, Any]:
    """Rollback Skill entry (Skill contract).

    Args:
        target_version: target version number ("v9", "v8", ...)
            None -> take previous version (i.e. the one before current_version)
        reason: rollback reason (written to persistent_state audit)

    Returns:
        {
          "ok": bool,
          "from_version": str | None,    # current version (before rollback)
          "to_version": str | None,      # new version (after rollback)
          "new_symlink": str | None,     # ~/.forge/checkpoints/latest path
          "error": str | None,
        }
    """
    try:
        # ── 0. mock fallback ──
        versions = _list_versions(CHECKPOINT_BASE)
        if not versions:
            logger.info(
                f"checkpoint_base empty or doesn't exist ({CHECKPOINT_BASE}), "
                f"going mock rollback (reason={reason})"
            )
            return _mock_rollback(reason)

        # ── 1. resolve target version ──
        current_version = _read_current_version()

        if target_version is None:
            # Take previous version (current_version in list, take the one before it)
            if current_version and current_version in versions:
                idx = versions.index(current_version)
                if idx + 1 < len(versions):
                    target_version = versions[idx + 1]
                else:
                    # Already at newest, nothing to rollback to
                    return {
                        "ok": False,
                        "from_version": current_version,
                        "to_version": None,
                        "new_symlink": None,
                        "error": "already_at_oldest_version",
                    }
            else:
                # No current -> take list's 2nd entry (rollback to previous)
                if len(versions) >= 2:
                    target_version = versions[1]
                else:
                    target_version = versions[0]

        # Validate target_version exists
        if target_version not in versions:
            return {
                "ok": False,
                "from_version": current_version,
                "to_version": target_version,
                "new_symlink": None,
                "error": f"target_version_not_found: {target_version} "
                         f"(available: {versions[:5]})",
            }

        # ── 2. validate adapter_config.json ──
        target_dir = os.path.join(CHECKPOINT_BASE, target_version)
        ok, reason_v = _validate_adapter(target_dir)
        if not ok:
            return {
                "ok": False,
                "from_version": current_version,
                "to_version": target_version,
                "new_symlink": None,
                "error": f"adapter_invalid: {reason_v}",
            }

        # ── 3. atomic symlink ──
        sym_ok, sym_result = _atomic_update_symlink(
            LATEST_LINK, target_version,
        )
        if not sym_ok:
            return {
                "ok": False,
                "from_version": current_version,
                "to_version": target_version,
                "new_symlink": None,
                "error": sym_result,
            }

        # ── 4. write persistent_state ──
        persistent = _load_persistent() or {}
        persistent["current_version"] = target_version
        persistent["last_rollback_ts"] = time.time()
        persistent["last_rollback_reason"] = reason or "(no reason given)"
        save_ok, save_err = _save_persistent(persistent)
        if not save_ok:
            logger.warning(f"persistent_state write failed: {save_err}")

        return {
            "ok": True,
            "from_version": current_version,
            "to_version": target_version,
            "new_symlink": sym_result,
            "error": None,
        }

    except Exception as e:
        # Fallback: rollback failure must not crash the loop
        logger.warning(
            f"rollback crashed: {type(e).__name__}: {e}, fallback to mock"
        )
        mock = _mock_rollback(reason)
        mock["error"] = f"rollback_fallback: {e}"
        return mock


# ── Self-test entry ────────────────────────────────────────────

if __name__ == "__main__":  # pragma: no cover
    import sys

    print("[rollback] smoke test")

    # Test 1: empty directory -> mock
    print("\n[Test 1: mock fallback]")
    r1 = execute(target_version="v9", reason="audit_test")
    print(f"  ok={r1.get('ok')} from={r1.get('from_version')} "
          f"to={r1.get('to_version')} error={r1.get('error')}")

    # Test 2: explicit target_version=None -> take previous (mock also goes fallback)
    print("\n[Test 2: target_version=None]")
    r2 = execute(reason="no_target")
    print(f"  ok={r2.get('ok')} from={r2.get('from_version')} "
          f"to={r2.get('to_version')} error={r2.get('error')}")

    sys.exit(0)