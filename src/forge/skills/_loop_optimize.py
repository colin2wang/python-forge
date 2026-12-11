"""skills/_loop_optimize.py — Forge full-parameter hyperparameter search orchestrator

Design goal:
  Without new external data, repeatedly run `writer_mabo_wangxo_v1` cleaned data
  with different (epochs, lr, batch, grad_accum, optim) combinations,
  run evaluate base vs adapter after each run,
  record into metrics.json + leaderboard.jsonl, pick lowest drift.

Usage:
  python3 -m skills._loop_optimize --goal writer_mabo_wangxo_v1 [--max-runs N]
"""
from __future__ import annotations
import os, sys, json, time, hashlib, argparse, subprocess, shutil
from typing import List, Dict, Any

FORGE_HOME = os.path.expanduser("~/.forge")
EXPERIMENT_DIR = os.path.join(FORGE_HOME, "experiments", "loop_log")
LEADERBOARD_PATH = os.path.join(EXPERIMENT_DIR, "leaderboard.jsonl")
os.makedirs(EXPERIMENT_DIR, exist_ok=True)


def _run_train(cand: Dict[str, Any], output_dir: str, jsonl_path: str) -> Dict[str, Any]:
    """run qlora_train full_finetune with this candidate's hyperparams.

    Critical: parse "checkpoint path: /path" line from stdout, because
    `last_run.txt` is globally shared and will be overwritten by concurrently running train."""
    cmd = [
        sys.executable, "-u", "-m", "skills.qlora_train",
        "--training-method", "full_finetune",
        "--goal", cand["goal"],
        "--epochs", str(cand["epochs"]),
        "--batch-size", str(cand["batch_size"]),
        "--grad-accum", str(cand["grad_accum"]),
        "--lr", str(cand["lr"]),
    ]
    print(f"[loop] train cmd: {' '.join(cmd)}", flush=True)
    t0 = time.time()
    proc = subprocess.run(cmd, cwd=FORGE_HOME, capture_output=True, text=True, timeout=1800)
    train_time = time.time() - t0
    print(f"[loop] train done in {train_time:.0f}s, exit={proc.returncode}", flush=True)
    if proc.returncode != 0 and not proc.stdout.endswith("[qlora_train] DONE" if False else "DONE"):
        # didn't finish writing
        cand["_train_stderr_tail"] = (proc.stderr or "")[-500:]
        cand["_train_stdout_tail"] = (proc.stdout or "")[-500:]

    # parse "checkpoint path: <path>" from stdout AND stderr (last resort: last_run.txt)
    checkpoint_path = None
    blob = (proc.stdout or "") + "\n" + (proc.stderr or "")
    for line in blob.splitlines():
        # match "[ts] [train_subprocess:xxx] checkpoint path: /home/..."
        if "checkpoint path:" in line:
            idx = line.find("checkpoint path:")
            tail = line[idx + len("checkpoint path:"):].strip()
            if tail and os.path.isdir(tail):
                checkpoint_path = tail
                break
            elif tail:
                # just set path, validate later
                checkpoint_path = tail
    # Fallback: if not parsed but last_run.txt is this plan's hash (heuristic), use last_run
    if not checkpoint_path or not os.path.isdir(checkpoint_path):
        lr_path = os.path.join(FORGE_HOME, "checkpoints", "last_run.txt")
        if os.path.isfile(lr_path):
            t_lr = open(lr_path).read().strip()
            # timestamp heuristic: if model_full exists after new train (< 1h), use last_run
            mf = os.path.join(t_lr, "model_full")
            if os.path.isdir(mf) and any(os.path.isfile(os.path.join(mf, f)) for f in ("config.json", "model.safetensors", "pytorch_model.bin")):
                # sanity: check mtime after this train's start time
                mt = max(os.path.getmtime(os.path.join(mf, f)) for f in os.listdir(mf) if os.path.isfile(os.path.join(mf, f)))
                if mt > t0:
                    checkpoint_path = t_lr
    cand["_train_time_s"] = round(train_time, 1)
    cand["_train_exit"] = proc.returncode
    cand["_checkpoint_dir"] = checkpoint_path

    if checkpoint_path:
        m_path = os.path.join(checkpoint_path, "metrics.json")
        if os.path.isfile(m_path):
            try:
                cand["_train_metrics"] = json.load(open(m_path))
            except Exception:
                pass

    # copy model_full to cand-specific output_dir.
    # Disk safety: check disk before each copy, < 10GB free then clean non-best candidate's old model_full
    import shutil as _sh
    free_gb = _sh.disk_usage(FORGE_HOME).free / (1024 ** 3)
    if free_gb < 10:
        # clean all non-current best (we identify best in main, here crudely clean old non-cand_dir model_full)
        loop_dir = EXPERIMENT_DIR
        for entry in os.listdir(loop_dir):
            sub = os.path.join(loop_dir, entry)
            if entry == os.path.basename(output_dir):
                continue  # skip current candidate
            if entry == "leaderboard.jsonl":
                continue
            mf = os.path.join(sub, "model_full")
            if os.path.isdir(mf):
                _sh.rmtree(mf, ignore_errors=True)
        print(f"[loop] disk pre-clean: {free_gb:.1f} GB free < 10 GB, freed old model_full copies", flush=True)
        free_gb = _sh.disk_usage(FORGE_HOME).free / (1024 ** 3)

    if checkpoint_path:
        mf = os.path.join(checkpoint_path, "model_full")
        if os.path.isdir(mf):
            dst = os.path.join(output_dir, "model_full")
            if os.path.isdir(dst):
                shutil.rmtree(dst)
            shutil.copytree(mf, dst)
            cand["_model_full_path"] = dst
    return cand


def _run_evaluate(base_path: str, adapter_path: str, output_path: str) -> Dict[str, Any]:
    """Run evaluate base vs adapter, parse drift metrics from output."""
    cmd = [
        sys.executable, "-u", "-m", "skills.evaluate",
        "--base", base_path,
        "--model-path", adapter_path,
        "--model-name", os.path.basename(os.path.dirname(adapter_path)),
        "--output", output_path,
    ]
    print(f"[loop] eval cmd: {' '.join(cmd)}", flush=True)
    t0 = time.time()
    proc = subprocess.run(cmd, cwd=FORGE_HOME, capture_output=True, text=True, timeout=1800)
    eval_time = time.time() - t0
    print(f"[loop] eval done in {eval_time:.0f}s, exit={proc.returncode}", flush=True)

    summary: Dict[str, Any] = {"_eval_time_s": round(eval_time, 1), "_eval_exit": proc.returncode}
    if os.path.isfile(output_path):
        try:
            r = json.load(open(output_path))
            cats = r.get("results", {}).get(os.path.basename(output_path).replace("eval_", "").replace(".json", ""), {})
            if not cats:
                # fallback: take first model name in results that isn't 'base'
                for k, v in r.get("results", {}).items():
                    if k != "base":
                        cats = v
                        break
            base_results = r.get("results", {}).get("base", {})
            # compute mean drift over categories
            if cats:
                drift_avg = sum(sum(vv.get("drift", 0) for vv in v.values()) / max(len(v), 1) for v in cats.values()) / max(len(cats), 1)
                narrative_avg = sum(sum(vv.get("narrative", 0) for vv in v.values()) / max(len(v), 1) for v in cats.values()) / max(len(cats), 1)
                base_drift = 0
                if base_results:
                    base_drift = sum(sum(vv.get("drift", 0) for vv in v.values()) / max(len(v), 1) for v in base_results.values()) / max(len(base_results), 1)
                summary["drift_avg"] = round(drift_avg, 3)
                summary["narrative_avg"] = round(narrative_avg, 3)
                summary["base_drift_avg"] = round(base_drift, 3)
                summary["drift_improvement"] = round(base_drift - drift_avg, 3)
        except Exception as e:
            summary["_eval_parse_error"] = str(e)
    return summary


def _make_candidate_id(cand: Dict[str, Any]) -> str:
    """Build stable candidate id from hyperparams (excluding internal _ fields)."""
    s = json.dumps({k: v for k, v in cand.items() if not k.startswith("_")}, sort_keys=True)
    return "loop-" + hashlib.sha256(s.encode()).hexdigest()[:10]


def _default_candidates(goal: str) -> List[Dict[str, Any]]:
    """Phase A candidates — wide net (lr x epochs x batch x optim)."""
    cands = []
    # small grid 4 candidates to keep loop short
    seeds = [
        # epochs, lr, batch, accum, optim
        (3, 1.5e-5, 1, 8, "paged_adamw_8bit"),
        (4, 2.0e-5, 1, 8, "paged_adamw_8bit"),
        (5, 2.0e-5, 1, 8, "paged_adamw_8bit"),
        (3, 1.0e-5, 1, 8, "paged_adamw_8bit"),
        (6, 2.0e-5, 1, 8, "paged_adamw_8bit"),
        (3, 2.0e-5, 2, 4, "paged_adamw_8bit"),
        (3, 2.0e-5, 1, 4, "paged_adamw_8bit"),
        (5, 1.0e-5, 2, 4, "paged_adamw_8bit"),
    ]
    for ep, lr, bs, ga, opt in seeds:
        cands.append({
            "goal": goal,
            "epochs": ep,
            "lr": lr,
            "batch_size": bs,
            "grad_accum": ga,
            "full_optim": opt,
            "gradient_checkpointing": True,
        })
    return cands


def _seed_to_candidate(base_cand: Dict[str, Any], seed: int) -> Dict[str, Any]:
    """Phase C: add random perturbation on base_cand using seed."""
    import random
    random.seed(seed)
    c = dict(base_cand)
    c["epochs"] = c["epochs"]  # same epoch
    c["lr"] = float(c["lr"]) * random.uniform(0.85, 1.15)
    c["batch_size"] = c["batch_size"]
    c["grad_accum"] = c["grad_accum"]
    c["_seed"] = seed
    return c


def main():
    """CLI entry: run Phase A grid search then Phase C seed refinement."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--goal", default="writer_mabo_wangxo_v1")
    ap.add_argument("--base", default=os.path.expanduser(
        "~/.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/7ae557604adf67be50417f59c2c2f167def9a775"))
    ap.add_argument("--max-runs", type=int, default=8, help="Phase A candidates")
    ap.add_argument("--phase-c-runs", type=int, default=3, help="Phase C best-cand seeds")
    ap.add_argument("--cleaned-jsonl", default=os.path.expanduser(
        "~/.forge/data/training/cleaned/writer_mabo_wangxo_v1.jsonl"))
    ap.add_argument("--phase-a-only", action="store_true")
    ap.add_argument("--phase-c-only", action="store_true")
    args = ap.parse_args()

    print(f"[loop] goal={args.goal} base={args.base} jsonl={args.cleaned_jsonl}")
    if not os.path.isfile(args.cleaned_jsonl):
        print(f"[loop] ERROR: cleaned jsonl not found: {args.cleaned_jsonl}")
        sys.exit(1)

    leaderboard = []
    if os.path.isfile(LEADERBOARD_PATH):
        with open(LEADERBOARD_PATH) as f:
            for line in f:
                line = line.strip()
                if line:
                    try: leaderboard.append(json.loads(line))
                    except: pass
    print(f"[loop] loaded leaderboard: {len(leaderboard)} previous entries")

    # ── Phase A: grid search ────────────────────────────────────
    if not args.phase_c_only:
        candidates = _default_candidates(args.goal)[:args.max_runs]
        for i, cand in enumerate(candidates):
            cand_id = _make_candidate_id(cand)
            cand_dir = os.path.join(EXPERIMENT_DIR, cand_id)
            os.makedirs(cand_dir, exist_ok=True)
            # skip if already evaluated
            already = [l for l in leaderboard if l.get("cand_id") == cand_id]
            if already:
                print(f"[loop] skip {cand_id} (already in leaderboard)")
                continue
            print(f"\n[loop] === Phase A [{i+1}/{len(candidates)}] {cand_id} ===")
            print(f"[loop] cand: {json.dumps(cand, ensure_ascii=False)}")

            # inject candidate's full_optim/gradient_checkpointing into yaml / training caller
            # qlora_train.py doesn't directly accept full_optim / gradient_checkpointing, needs patch
            c1 = _run_train(cand, cand_dir, args.cleaned_jsonl)
            model_full = c1.get("_model_full_path")
            if not model_full or not os.path.isdir(model_full):
                print(f"[loop] no model_full produced, skipping eval")
                record = {**c1, "cand_id": cand_id, "phase": "A", "ok": False}
                leaderboard.append(record)
                with open(LEADERBOARD_PATH, "a") as f:
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")
                continue

            eval_path = os.path.join(cand_dir, "eval.json")
            c2 = _run_evaluate(args.base, model_full, eval_path)
            record = {**c1, **c2, "cand_id": cand_id, "phase": "A", "ok": True}
            leaderboard.append(record)
            with open(LEADERBOARD_PATH, "a") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
            print(f"[loop] record: drift_avg={record.get('drift_avg', '?')} "
                  f"(base={record.get('base_drift_avg', '?')}, "
                  f"improve={record.get('drift_improvement', '?')})")

    # ── Phase B: pick best ────────────────────────────────────
    by_phase_a = [l for l in leaderboard if l.get("phase") == "A" and l.get("ok")]
    by_phase_a.sort(key=lambda x: x.get("drift_avg", 99))
    if not by_phase_a:
        print(f"[loop] no successful Phase A runs — aborting")
        sys.exit(2)

    best_a = by_phase_a[0]
    print(f"\n[loop] === Phase A leaderboard top 3 ===")
    for i, l in enumerate(by_phase_a[:3]):
        print(f"[loop]  {i+1}. drift={l.get('drift_avg')} cand={l['cand_id']} params={json.dumps({k: l[k] for k in ('epochs','lr','batch_size','grad_accum','full_optim')})}")

    if args.phase_a_only:
        print(f"[loop] --phase-a-only: stopping after leaderboard")
        return

    # ── Phase C: best cand multi-seed refinement ────────────────
    base_cand = {k: best_a[k] for k in ("goal", "epochs", "lr", "batch_size", "grad_accum", "full_optim", "gradient_checkpointing") if k in best_a}
    for seed_i in range(args.phase_c_runs):
        cand = _seed_to_candidate(base_cand, seed=seed_i + 1)
        cand_id = _make_candidate_id(cand)
        cand_dir = os.path.join(EXPERIMENT_DIR, cand_id)
        os.makedirs(cand_dir, exist_ok=True)
        already = [l for l in leaderboard if l.get("cand_id") == cand_id]
        if already:
            print(f"[loop] skip phase-C {cand_id} (already done)")
            continue
        print(f"\n[loop] === Phase C [{seed_i+1}/{args.phase_c_runs}] seed={seed_i+1} ===")
        c1 = _run_train(cand, cand_dir, args.cleaned_jsonl)
        model_full = c1.get("_model_full_path")
        if not model_full or not os.path.isdir(model_full):
            record = {**c1, "cand_id": cand_id, "phase": "C", "ok": False}
            leaderboard.append(record)
            with open(LEADERBOARD_PATH, "a") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
            continue
        eval_path = os.path.join(cand_dir, "eval.json")
        c2 = _run_evaluate(args.base, model_full, eval_path)
        record = {**c1, **c2, "cand_id": cand_id, "phase": "C", "ok": True, "_best_a_cand": best_a["cand_id"]}
        leaderboard.append(record)
        with open(LEADERBOARD_PATH, "a") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    # Final sort by drift
    final = [l for l in leaderboard if l.get("ok")]
    final.sort(key=lambda x: x.get("drift_avg", 99))
    best = final[0]
    print(f"\n[loop] === FINAL LEADERBOARD top 3 ===")
    for i, l in enumerate(final[:3]):
        print(f"[loop]  {i+1}. drift={l.get('drift_avg'):.3f} "
              f"improve={l.get('drift_improvement'):.3f} "
              f"cand={l['cand_id']} "
              f"params={json.dumps({k: l.get(k) for k in ('epochs','lr','batch_size','grad_accum','full_optim','phase')})}")

    print(f"\n[loop] === BEST ADAPTER ===")
    print(f"[loop] path: {best.get('_model_full_path')}")
    print(f"[loop] drift_avg: {best.get('drift_avg')}")
    print(f"[loop] params: epochs={best.get('epochs')} lr={best.get('lr')} batch={best.get('batch_size')} accum={best.get('grad_accum')}")


if __name__ == "__main__":
    main()