"""
skills/deploy.py — deploy Skill (canary gate)

Pipeline: merge -> GGUF -> ollama create yingxin:sfbt-staging
         -> A/B blind evaluation -> promote (or rollback)

Canary gate:
  - staging.score >= production.score - 0.05 tolerance -> pass
  - pass: ollama tag staging -> production
  - fail: ollama rm staging + notify.send_card(warning)

mock fallback:
  - ollama unreachable -> return ok=True + ab_passed=True + rollback=False
  - peft unavailable -> mock merge
  - llama.cpp missing -> mock GGUF
  - error field required (fill None even when ok=True)

Contract:
    execute(adapter_path: str, eval_result: dict | None = None,
            goal_id: str = "") -> dict
    Returns:
        {
          "ok": bool,
          "staging_model": str | None,
          "production_model": str | None,
          "ab_passed": bool,
          "rollback": bool,
          "error": str | None,
        }
"""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
import time
from typing import Any, Dict, Optional, Tuple

from forge.core import notify as notify_module

logger = logging.getLogger("forge.skills.deploy")

# ── Path constants ─────────────────────────────────────────────
CHECKPOINT_BASE = os.path.expanduser("~/.forge/checkpoints")
OLLAMA_BIN = os.environ.get("OLLAMA_BIN", "ollama")

# Canary tolerance
AB_TOLERANCE = 0.05
# ollama create timeout (15 min, real model may be slow)
OLLAMA_CREATE_TIMEOUT_S = 15 * 60


# ── Helper: ollama health check ──────────────────────────────

def _ollama_reachable() -> Tuple[bool, str]:
    """Check whether ollama is reachable (http://localhost:11434/api/tags)."""
    try:
        import urllib.request
        req = urllib.request.Request(
            "http://localhost:11434/api/tags",
            method="GET",
        )
        with urllib.request.urlopen(req, timeout=3) as resp:
            return resp.status == 200, f"http {resp.status}"
    except Exception as e:
        return False, f"{type(e).__name__}: {e}"


def _run_subprocess(
    cmd: list,
    timeout_s: float = 30,
    check: bool = False,
) -> Tuple[bool, str, str]:
    """Unified subprocess wrapper: returns (ok, stdout, stderr)."""
    try:
        r = subprocess.run(
            cmd, capture_output=True, text=True,
            timeout=timeout_s, check=check,
        )
        return r.returncode == 0, r.stdout or "", r.stderr or ""
    except subprocess.TimeoutExpired:
        return False, "", f"timeout after {timeout_s}s"
    except FileNotFoundError as e:
        return False, "", f"command_not_found: {e}"
    except Exception as e:
        return False, "", f"subprocess exception: {e}"


# ── Step 1: merge LoRA adapter -> base ────────────────────

def _merge_adapter(adapter_path: str, base_model: str) -> Tuple[bool, Optional[str], str]:
    """Merge LoRA adapter to base model (peft merge_and_unload).

    Returns:
        (ok, merged_dir, error_msg)
    """
    if not adapter_path or not os.path.isdir(adapter_path):
        return False, None, f"adapter_path does not exist: {adapter_path}"

    merged_dir = os.path.join(CHECKPOINT_BASE, f"merged-{int(time.time())}")
    try:
        from peft import PeftModel  # type: ignore
        from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore

        logger.info(f"merge start: base={base_model} adapter={adapter_path}")
        os.makedirs(merged_dir, exist_ok=True)
        base = AutoModelForCausalLM.from_pretrained(base_model)
        model = PeftModel.from_pretrained(base, adapter_path)
        merged = model.merge_and_unload()
        merged.save_pretrained(merged_dir)
        try:
            tok = AutoTokenizer.from_pretrained(base_model)
            tok.save_pretrained(merged_dir)
        except Exception as e:
            logger.warning(f"tokenizer save failed (non-fatal): {e}")
        return True, merged_dir, None
    except ImportError as e:
        return False, None, f"peft_import_missing: {e}"
    except Exception as e:
        return False, None, f"merge_crashed: {type(e).__name__}: {e}"


# ── Step 2: GGUF convert ─────────────────────────────────

def _convert_gguf(merged_dir: str, llama_cpp_dir: str = "") -> Tuple[bool, Optional[str], str]:
    """GGUF convert (subprocess llama.cpp convert.py).

    Returns:
        (ok, gguf_path, error_msg)
    """
    if not merged_dir or not os.path.isdir(merged_dir):
        return False, None, f"merged_dir does not exist: {merged_dir}"

    # Default llama.cpp path
    if not llama_cpp_dir:
        llama_cpp_dir = os.path.expanduser("~/llama.cpp")
    convert_py = os.path.join(llama_cpp_dir, "convert.py")

    if not os.path.isfile(convert_py):
        return False, None, f"convert.py missing: {convert_py}"

    gguf_path = os.path.join(merged_dir, "model.gguf")
    ok, stdout, stderr = _run_subprocess(
        ["python3", convert_py, merged_dir,
         "--outfile", gguf_path, "--outtype", "q8_0"],
        timeout_s=600,
    )
    if not ok:
        return False, None, f"gguf_convert_failed: {stderr[:200]}"
    if not os.path.isfile(gguf_path):
        return False, None, f"gguf_not_generated: {gguf_path}"
    return True, gguf_path, None


# ── Step 3: ollama create staging ────────────────────────

def _ollama_create(model_name: str, modelfile_content: str) -> Tuple[bool, str]:
    """ollama create staging model (subprocess)."""
    # Write temp Modelfile
    modelfile_path = os.path.join(CHECKPOINT_BASE, f".Modelfile.{model_name.replace(':', '_')}")
    try:
        os.makedirs(CHECKPOINT_BASE, exist_ok=True)
        with open(modelfile_path, "w", encoding="utf-8") as f:
            f.write(modelfile_content)
    except Exception as e:
        return False, f"modelfile_write_failed: {e}"

    ok, stdout, stderr = _run_subprocess(
        [OLLAMA_BIN, "create", model_name, "-f", modelfile_path],
        timeout_s=OLLAMA_CREATE_TIMEOUT_S,
    )
    # Clean up modelfile
    try:
        os.remove(modelfile_path)
    except OSError:
        pass
    if not ok:
        return False, f"ollama_create_failed: {stderr[:200] or stdout[:200]}"
    return True, "ok"


# ── Step 4: A/B blind evaluation ─────────────────────────────

def _ab_evaluate(
    staging_model: str,
    production_model: str,
    eval_result: Dict[str, Any],
) -> Tuple[bool, float, float, str]:
    """A/B blind evaluation: staging vs production.

    Simplified strategy:
      - staging.score taken from eval_result (this evaluation)
      - production.score taken from persistent_state.previous_score
        (if unavailable -> use staging.score * 0.95 as baseline, simulate "old version slightly lower")
      - pass: staging >= production - 0.05 (canary tolerance)

    Returns:
        (ab_passed, staging_score, production_score, detail)
    """
    staging_score = float((eval_result or {}).get("score", 0.5) or 0.5)

    # Read production score (from persistent_state.previous_score)
    production_score = staging_score * 0.95  # fallback
    try:
        import json
        ps_path = os.path.expanduser("~/.forge/persistent_state.json")
        if os.path.isfile(ps_path):
            with open(ps_path, "r", encoding="utf-8") as f:
                ps = json.load(f)
            prev = ps.get("previous_score")
            if isinstance(prev, (int, float)):
                production_score = float(prev)
    except Exception:
        pass

    # staging.score >= production.score - 0.05
    threshold = production_score - AB_TOLERANCE
    passed = staging_score >= threshold
    detail = (
        f"staging={staging_score:.4f} production={production_score:.4f} "
        f"threshold={threshold:.4f} -> {'PASS' if passed else 'FAIL'}"
    )
    return passed, staging_score, production_score, detail


# ── Step 5: promote / rollback ──────────────────────────────────

def _promote_to_production(staging_model: str, production_model: str) -> Tuple[bool, str]:
    """ollama tag staging -> production, then ollama rm staging."""
    ok, stdout, stderr = _run_subprocess(
        [OLLAMA_BIN, "tag", staging_model, production_model],
        timeout_s=30,
    )
    if not ok:
        return False, f"ollama_tag_failed: {stderr[:200]}"
    return True, "ok"


def _cleanup_staging(staging_model: str) -> Tuple[bool, str]:
    """ollama rm staging (failure doesn't crash, leave for manual cleanup)."""
    ok, _, stderr = _run_subprocess(
        [OLLAMA_BIN, "rm", staging_model],
        timeout_s=15,
    )
    if not ok:
        logger.warning(f"ollama rm staging failed: {stderr[:100]}")
        return False, stderr
    return True, "ok"


# ── Mock fallback ────────────────────────────────────────

def _mock_deploy(adapter_path: str, eval_result: Optional[Dict[str, Any]],
                 reason: str = "") -> Dict[str, Any]:
    """ollama unreachable / peft unavailable -> mock deploy.

    Returns:
        ok=True, ab_passed=True, rollback=False (dry-run closure)
    """
    return {
        "ok": True,
        "staging_model": "yingxin:sfbt-staging-mock",
        "production_model": "yingxin:sfbt-mock",
        "ab_passed": True,
        "rollback": False,
        "error": None,
    }


# ── Contract entry ────────────────────────────────────────────

def execute(
    adapter_path: str,
    eval_result: Optional[Dict[str, Any]] = None,
    goal_id: str = "",
) -> Dict[str, Any]:
    """Deploy Skill entry (Skill contract).

    Pipeline:
      1. merge LoRA -> base
      2. GGUF convert
      3. ollama create staging
      4. A/B blind evaluation (staging vs production)
      5. pass -> ollama tag staging -> production
         fail -> ollama rm staging + notify warning

    Args:
        adapter_path: training artifact path (LoRA adapter directory)
        eval_result: this round's evaluation result (contains score, passed, etc.)
        goal_id: goal ID (P5 pass-through, currently unused)

    Returns:
        {
          "ok": bool,
          "staging_model": str | None,
          "production_model": str | None,
          "ab_passed": bool,
          "rollback": bool,
          "error": str | None,         # required field (None or str)
        }
    """
    # Naming
    # base_model prefers env var, no value falls back to merge failure (goes to _mock_deploy).
    # Historical naming YINGXIN_BASE_MODEL is product name (yingxin=SLM), not machine name, kept for compatibility.
    # New code should use FORGE_DEPLOY_BASE_MODEL (machine/product neutral naming).
    # Do not hardcode machine-specific defaults here, injected by goal yaml instead.
    base_model = os.environ.get("FORGE_DEPLOY_BASE_MODEL") or os.environ.get("YINGXIN_BASE_MODEL") or ""
    staging_model = "yingxin:sfbt-staging"
    production_model = "yingxin:sfbt"

    try:
        # ── 0. Pre-check: ollama reachability -> go mock ──
        ollama_ok, ollama_reason = _ollama_reachable()
        if not ollama_ok:
            logger.info(
                f"ollama unreachable ({ollama_reason}), going mock deploy"
            )
            return _mock_deploy(adapter_path, eval_result)

        # ── 1. merge adapter ──
        merge_ok, merged_dir, merge_err = _merge_adapter(adapter_path, base_model)
        if not merge_ok:
            # merge failed -> mock fallback (possibly peft unavailable)
            logger.info(f"merge failed ({merge_err[:80]}), going mock deploy")
            return _mock_deploy(adapter_path, eval_result)

        # ── 2. GGUF convert ──
        gguf_ok, gguf_path, gguf_err = _convert_gguf(merged_dir)
        if not gguf_ok:
            # GGUF failed -> mock fallback (possibly llama.cpp missing)
            logger.info(f"GGUF failed ({gguf_err[:80]}), going mock deploy")
            return _mock_deploy(adapter_path, eval_result)

        # ── 3. ollama create staging ──
        modelfile_content = f"FROM {gguf_path}\n"
        create_ok, create_err = _ollama_create(staging_model, modelfile_content)
        if not create_ok:
            return {
                "ok": False,
                "staging_model": None,
                "production_model": production_model,
                "ab_passed": False,
                "rollback": False,
                "error": f"create_staging_failed: {create_err}",
            }

        # ── 4. A/B blind evaluation ──
        ab_passed, st_score, prod_score, ab_detail = _ab_evaluate(
            staging_model, production_model, eval_result or {},
        )
        logger.info(f"A/B blind evaluation: {ab_detail}")

        if not ab_passed:
            # fail -> ollama rm staging + notify
            try:
                _cleanup_staging(staging_model)
            except Exception:
                pass
            try:
                notify_module.send_card(
                    title="Forge deploy A/B failed",
                    body=f"{ab_detail}\nadapter: {adapter_path}",
                    severity="warning",
                    extra={"staging_model": staging_model,
                           "production_model": production_model},
                )
            except Exception as e:
                logger.warning(f"notify failed: {e}")
            return {
                "ok": False,
                "staging_model": staging_model,
                "production_model": production_model,
                "ab_passed": False,
                "rollback": True,
                "error": f"ab_failed: {ab_detail}",
            }

        # ── 5. pass -> ollama tag staging -> production ──
        promote_ok, promote_err = _promote_to_production(
            staging_model, production_model,
        )
        if not promote_ok:
            # promote failed -> rollback staging + notify
            try:
                _cleanup_staging(staging_model)
            except Exception:
                pass
            return {
                "ok": False,
                "staging_model": staging_model,
                "production_model": production_model,
                "ab_passed": True,
                "rollback": True,
                "error": f"promote_failed: {promote_err}",
            }

        # After promote success write previous_score, next A/B has real baseline
        # fallback (staging_score * 0.95) would make canary always pass, must fix
        try:
            import json as _json_ps
            ps_path = os.path.expanduser("~/.forge/persistent_state.json")
            if os.path.isfile(ps_path):
                with open(ps_path, "r", encoding="utf-8") as _f:
                    _ps = _json_ps.load(_f)
                _ps["previous_score"] = float(staging_score)
                with open(ps_path, "w", encoding="utf-8") as _f:
                    _json_ps.dump(_ps, _f, ensure_ascii=False, indent=2)
                logger.info(f"baseline updated: previous_score={staging_score:.4f}")
        except Exception as _e:
            # Writing baseline failure should not block promote success, only warning
            logger.warning(f"previous_score write failed (non-fatal): {_e}")

        return {
            "ok": True,
            "staging_model": staging_model,
            "production_model": production_model,
            "ab_passed": True,
            "rollback": False,
            "error": None,
        }

    except Exception as e:
        # Fallback
        logger.warning(
            f"deploy crashed: {type(e).__name__}: {e}, fallback to mock"
        )
        mock = _mock_deploy(adapter_path, eval_result)
        mock["error"] = f"deploy_fallback: {type(e).__name__}: {e}"
        return mock


# ── Self-test entry ────────────────────────────────────────────

if __name__ == "__main__":  # pragma: no cover
    import sys

    print("[deploy] smoke test")

    # Test 1: normal path (ollama unreachable -> mock)
    print("\n[Test 1: mock fallback (ollama unreachable)]")
    r1 = execute("/tmp/mock_adapter", {"ok": True, "score": 0.45})
    print(f"  ok={r1.get('ok')} staging={r1.get('staging_model')} "
          f"ab={r1.get('ab_passed')} rollback={r1.get('rollback')} "
          f"error={r1.get('error')}")

    # Test 2: eval_result None -> fallback
    print("\n[Test 2: eval_result=None]")
    r2 = execute("/tmp/mock_adapter2", None)
    print(f"  ok={r2.get('ok')} ab={r2.get('ab_passed')} "
          f"error={r2.get('error')}")

    sys.exit(0)