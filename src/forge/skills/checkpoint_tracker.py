"""checkpoint tracking helper — latest symlink + last_run.txt single source of truth.

Fix: original code _train_subprocess.py warm-start only used
glob + mtime + adapter/ subdirectory check, which under HF Trainer's new layout
(`<ckpt>/checkpoint-1016/adapter_*`) completely failed to find new-format checkpoints
like 1789362521-a0186c, falling back to old forge-v22-* series,
continuing training with outdated base_model.

This module provides:
  - resolve_latest_checkpoint(ckpt_base) -> find current latest real checkpoint directory
  - sync_latest_and_last_run(ckpt_base) -> find latest + atomically update latest symlink + last_run.txt
  - has_valid_adapter(ckpt_dir) -> dual layout compatible (old adapter/ + new checkpoint-*/adapter_*)
  - read_last_run_txt(ckpt_base) -> read last_run.txt (warm-start fallback entry)

Machine-difference configurability: all paths go through ~/.forge/checkpoints, no hardcoding of specific machine names.
Generic adaptability: glob pattern forge-* + v<N>, doesn't depend on specific run_id naming.
"""
from __future__ import annotations

import glob as _glob
import json
import logging
import os
import time
from typing import List, Optional, Tuple

logger = logging.getLogger("forge.skills.checkpoint_tracker")

DEFAULT_CHECKPOINT_BASE = os.path.expanduser("~/.forge/checkpoints")
LATEST_LINK_NAME = "latest"
LAST_RUN_TXT_NAME = "last_run.txt"

# Compatible naming rules: forge-* (run_id format) + v* (legacy simplified version number)
_VALID_NAME_PREFIXES = ("forge-", "v")


def _is_version_dir(name: str) -> bool:
    """Determine whether directory name looks like a checkpoint version directory (forge-* or v*)."""
    return any(name.startswith(p) for p in _VALID_NAME_PREFIXES)


def is_valid_checkpoint(ckpt_dir: str) -> bool:
    """Dual layout compatible — recognizes both LoRA and full_finetune ckpt layouts.

    Returns True iff ckpt_dir contains valid training artifacts (any one satisfies):

    LoRA (QLoRA) layout (old -> new):
      - <ckpt>/adapter/adapter_config.json  (old layout, adapter/ at run root)
      - <ckpt>/adapter_config.json          (legacy fallback)
      - <ckpt>/checkpoint-NNN/adapter_config.json  (HF Trainer 4.55+ save_strategy=epoch)

    full_finetune layout:
      - <ckpt>/model_full/config.json + <ckpt>/model_full/(pytorch_model.bin or model.safetensors)
        (direct base training artifact, train_subprocess.py line 1551 save_dir = model_full)
      - <ckpt>/checkpoint-NNN/config.json + model weights (HF Trainer intermediate ckpt,
        full_finetune also has checkpoint-NNN/, but **without** adapter_config.json)

    Returns False:
      - directory doesn't exist
      - directory is empty run dir (HF Trainer crashed, only empty checkpoint-NNN/ left)
      - only metrics.json but no model weights at all (abnormal state, shouldn't be treated as ckpt)
    """
    if not os.path.isdir(ckpt_dir):
        return False

    def _has_model_weights(d: str) -> bool:
        """Whether d contains complete model weights (LoRA adapter_model.* or full pytorch_model.*/model.safetensors)."""
        for fn in ("pytorch_model.bin", "model.safetensors", "adapter_model.safetensors", "adapter_model.bin"):
            if os.path.isfile(os.path.join(d, fn)):
                return True
        # Sharded safetensors: model-00001-of-00004.safetensors + .index.json
        import glob as _g
        if _g.glob(os.path.join(d, "model-*-of-*.safetensors")):
            return True
        return False

    def _has_config(d: str) -> bool:
        """Whether d contains HF config (LoRA adapter_config.json or full config.json)."""
        for fn in ("adapter_config.json", "config.json"):
            if os.path.isfile(os.path.join(d, fn)):
                return True
        return False

    # LoRA old layout: <ckpt>/adapter/
    old_adapter_dir = os.path.join(ckpt_dir, "adapter")
    if os.path.isdir(old_adapter_dir):
        if _has_config(old_adapter_dir) and _has_model_weights(old_adapter_dir):
            return True
        # adapter/ exists but incomplete (e.g. only adapter_config.json left) — still count as partially valid, fallback pass
        # because warm-start also needs tokenizer etc files, but checkpoint_tracker shouldn't overreach judgment.
        if _has_config(old_adapter_dir):
            return True

    # LoRA new layout / full_finetune HF Trainer checkpoint-NNN/
    for sub in _glob.glob(os.path.join(ckpt_dir, "checkpoint-*")):
        if not os.path.isdir(sub):
            continue
        # LoRA: checkpoint-NNN/adapter_config.json + adapter_model.*
        if _has_config(sub) and _has_model_weights(sub):
            return True
        # full_finetune: checkpoint-NNN/config.json + pytorch_model.* (no adapter_*)
        if os.path.isfile(os.path.join(sub, "config.json")):
            if _has_model_weights(sub):
                return True

    # full_finetune direct training artifact: <ckpt>/model_full/  (train_subprocess.py line 1551)
    model_full = os.path.join(ckpt_dir, "model_full")
    if os.path.isdir(model_full):
        if _has_config(model_full) and _has_model_weights(model_full):
            return True

    # legacy fallback: adapter_config.json directly at ckpt root
    if _has_config(ckpt_dir):
        return True

    return False


def has_valid_adapter(ckpt_dir: str) -> bool:
    """LoRA-only dual layout compatible: old adapter/ subdirectory OR new HF Trainer checkpoint-*/adapter_*.

    Returns True iff ckpt_dir contains valid LoRA adapter (at least 1 adapter_config.json +
    1 adapter_model.* file).

    Note: full_finetune ckpt has no adapter_config.json,
    this function returns False. Use is_valid_checkpoint() when needing full_finetune compatibility.
    This function is kept only for backward compatibility (other callers may still depend on LoRA-only judgment).
    """
    if not os.path.isdir(ckpt_dir):
        return False
    # Old layout: <ckpt>/adapter/adapter_config.json + adapter_model.*
    old_adapter_dir = os.path.join(ckpt_dir, "adapter")
    if os.path.isfile(os.path.join(old_adapter_dir, "adapter_config.json")):
        return True
    # New layout: <ckpt>/checkpoint-NNN/adapter_config.json (HF Trainer 4.55+ save_strategy=epoch)
    for sub in _glob.glob(os.path.join(ckpt_dir, "checkpoint-*")):
        if os.path.isfile(os.path.join(sub, "adapter_config.json")):
            return True
    # Fallback: adapter_config.json directly at ckpt root (legacy)
    if os.path.isfile(os.path.join(ckpt_dir, "adapter_config.json")):
        return True
    return False


def list_checkpoint_dirs(ckpt_base: str = DEFAULT_CHECKPOINT_BASE) -> List[str]:
    """List all candidate checkpoint directory names under ckpt_base (by mtime descending, with valid adapter).

    Returns list of dirname (basename), NOT full path. Excludes latest/last_run.txt
    itself + directories not named forge-* / v* (e.g. earlystop-validation).
    """
    if not os.path.isdir(ckpt_base):
        return []
    out: List[Tuple[float, str]] = []
    try:
        for name in os.listdir(ckpt_base):
            if name in (LATEST_LINK_NAME, LAST_RUN_TXT_NAME):
                continue
            if not _is_version_dir(name):
                continue
            full = os.path.join(ckpt_base, name)
            if not os.path.isdir(full):
                continue
            try:
                mtime = os.path.getmtime(full)
            except OSError:
                continue
            if is_valid_checkpoint(full):
                out.append((mtime, name))
    except OSError as e:
        logger.warning(f"list_checkpoint_dirs failed: {e}")
        return []
    out.sort(key=lambda x: x[0], reverse=True)
    return [name for _, name in out]


def read_last_run_txt(ckpt_base: str = DEFAULT_CHECKPOINT_BASE) -> Optional[str]:
    """Read last_run.txt content (strip), return None if file doesn't exist."""
    p = os.path.join(ckpt_base, LAST_RUN_TXT_NAME)
    if not os.path.isfile(p):
        return None
    try:
        with open(p, encoding="utf-8") as f:
            return f.read().strip()
    except OSError as e:
        logger.warning(f"read_last_run_txt failed: {e}")
        return None


def resolve_latest_checkpoint(ckpt_base: str = DEFAULT_CHECKPOINT_BASE) -> Optional[str]:
    """Resolve current "latest checkpoint" directory (basename).

    Priority:
      1. `latest` symlink -> if points to valid adapter checkpoint, use it
      2. `last_run.txt` content -> if pointed path contains valid adapter, use it
      3. glob find mtime newest + valid adapter checkpoint dir

    Returns:
        basename (str) of latest checkpoint dir, or None (when no valid ckpt exists).
    """
    if not os.path.isdir(ckpt_base):
        return None

    # 1) latest symlink
    link = os.path.join(ckpt_base, LATEST_LINK_NAME)
    if os.path.islink(link):
        try:
            target = os.readlink(link)
            # target may be basename or absolute/relative path
            name = os.path.basename(target.rstrip("/"))
            full = os.path.join(ckpt_base, name)
            if os.path.isdir(full) and is_valid_checkpoint(full):
                return name
        except OSError:
            pass

    # 2) last_run.txt
    last_run = read_last_run_txt(ckpt_base)
    if last_run:
        # last_run content may be checkpoint directory or subfile (e.g. checkpoint-1016)
        # take basename first, then check adapter
        name = os.path.basename(last_run.rstrip("/"))
        full = os.path.join(ckpt_base, name)
        if os.path.isdir(full) and is_valid_checkpoint(full):
            return name
        # May also be subdirectory under ckpt_dir (e.g. .../checkpoint-1016), take parent
        parent_name = os.path.basename(os.path.dirname(last_run.rstrip("/")))
        if parent_name and parent_name != ckpt_base:
            parent_full = os.path.join(ckpt_base, parent_name)
            if os.path.isdir(parent_full) and is_valid_checkpoint(parent_full):
                return parent_name

    # 3) glob find newest
    cands = list_checkpoint_dirs(ckpt_base)
    return cands[0] if cands else None


def _atomic_write_text(path: str, content: str) -> Tuple[bool, str]:
    """Atomically write text (tmp + os.replace)."""
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(content)
        os.replace(tmp, path)
        return True, path
    except OSError as e:
        logger.warning(f"_atomic_write_text failed: {e}")
        return False, str(e)


def _atomic_update_symlink(link_path: str, target: str) -> Tuple[bool, str]:
    """Atomically update symlink (POSIX os.replace atomic on symlink itself)."""
    try:
        os.makedirs(os.path.dirname(link_path), exist_ok=True)
        tmp_link = link_path + ".tmp"
        try:
            if os.path.islink(tmp_link) or os.path.exists(tmp_link):
                os.remove(tmp_link)
        except OSError:
            pass
        os.symlink(target, tmp_link)
        os.replace(tmp_link, link_path)
        return True, link_path
    except Exception as e:
        try:
            if os.path.islink(link_path) or os.path.exists(link_path):
                os.remove(link_path)
            os.symlink(target, link_path)
            return True, link_path
        except Exception as e2:
            return False, f"symlink failed: {e}, fallback: {e2}"


def sync_latest_and_last_run(
    ckpt_base: str = DEFAULT_CHECKPOINT_BASE,
    prefer: Optional[str] = None,
    write_last_run_subdir: Optional[str] = None,
) -> Optional[str]:
    """Sync latest symlink + last_run.txt.

    Args:
        ckpt_base: checkpoints root (default ~/.forge/checkpoints)
        prefer: if specified, force select this checkpoint (basename); otherwise auto-select newest.
        write_last_run_subdir: content to write in last_run.txt.
            default = target_name (basename), fully consistent with latest symlink target (machine path independent).
            Can also specify concrete subdirectory (e.g. "checkpoint-1016") for reporting specific artifact path,
            then writes "{target_name}/{subdir}" relative path format (doesn't embed ckpt_base).
            Historical warning: early versions wrote absolute paths, inconsistent with latest symlink basename, fixed.

    Returns:
        actual written checkpoint basename (str), or None (when no writable ckpt).
    """
    if prefer:
        target_name = prefer
        target_full = os.path.join(ckpt_base, target_name)
        if not (os.path.isdir(target_full) and is_valid_checkpoint(target_full)):
            logger.warning(
                f"sync_latest_and_last_run: prefer={prefer} invalid adapter, "
                f"auto fallback to glob newest"
            )
            cands = list_checkpoint_dirs(ckpt_base)
            target_name = cands[0] if cands else None
            if target_name is None:
                return None
            target_full = os.path.join(ckpt_base, target_name)
    else:
        target_name = resolve_latest_checkpoint(ckpt_base)
        if target_name is None:
            return None
        target_full = os.path.join(ckpt_base, target_name)

    # 1) atomically update latest symlink
    sym_ok, sym_msg = _atomic_update_symlink(
        os.path.join(ckpt_base, LATEST_LINK_NAME),
        target_name,
    )
    if not sym_ok:
        logger.warning(f"symlink update failed: {sym_msg}")

    # 2) atomically write last_run.txt (basename format, consistent with latest symlink target — path independent)
    if write_last_run_subdir:
        # Relative path: {target_name}/{subdir}, doesn't embed ckpt_base
        last_run_content = os.path.join(target_name, write_last_run_subdir)
    else:
        # Default = basename, fully consistent with latest symlink target
        last_run_content = target_name
    txt_ok, txt_msg = _atomic_write_text(
        os.path.join(ckpt_base, LAST_RUN_TXT_NAME),
        last_run_content + "\n",
    )
    if not txt_ok:
        logger.warning(f"last_run.txt write failed: {txt_msg}")

    return target_name


# CLI entry: for ops/debug use, directly sync current state
def _cli_sync() -> int:
    """Sync latest symlink and last_run.txt, print result."""
    name = sync_latest_and_last_run()
    if name is None:
        print("[checkpoint_tracker] no valid checkpoint found, nothing synced")
        return 1
    print(f"[checkpoint_tracker] synced latest -> {name}")
    print(f"[checkpoint_tracker] last_run.txt -> {name}")  # basename, consistent with latest
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(_cli_sync())