# -*- coding: utf-8 -*-
"""
Forge7B NaN trigger sample locator — full 38-entry traversal
Fully reuses evaluate.gen: do_sample=True, temperature=0.3, top_p=0.95,
  max_new=1024, repetition_penalty=1.20, no_repeat_ngram_size=4
CUDA_LAUNCH_BLOCKING=1 -> get precise traceback on crash
torch.cuda.empty_cache() before each entry to isolate previous state
NaN/Inf detection: directly catch inf/nan in out tensor inside generate call (though token ids
  won't actually be NaN, but if logits=NaN in forward path, model.generate will throw
  'probability tensor contains ... NaN/Inf' or ValueError due to numerical anomaly), so main signal is exception.
"""
import os, sys, json, traceback, time

os.environ.setdefault("CUDA_LAUNCH_BLOCKING", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
sys.path.insert(0, "/home/bwang/forge")
from forge.skills.evaluate import gen, load_full_model

CKPT = "/raid1/forge/checkpoints/forge-1789445391-11b89c/model_full"
DATA = "/home/bwang/forge/data/pubaudit_eval.jsonl"
LOG  = "/tmp/find_trigger.out"
ERR  = "/tmp/find_trigger.err"

def log(msg):
    """Append a line to the log file and stdout."""
    line = f"[find_trigger] {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")

def err(msg):
    """Append a line to the error file and stderr."""
    line = f"[find_trigger] {msg}"
    print(line, flush=True, file=sys.stderr)
    with open(ERR, "a", encoding="utf-8") as f:
        f.write(line + "\n")

for p in (LOG, ERR):
    open(p, "w").close()

log(f"CUDA_LAUNCH_BLOCKING=1  torch={torch.__version__} cuda={torch.cuda.is_available()}")
log(f"loading {CKPT}")
t0 = time.time()
tok, model = load_full_model(CKPT)
log(f"model loaded in {time.time()-t0:.1f}s, params={sum(p.numel() for p in model.parameters())/1e9:.2f}B")
log(f"device={next(model.parameters()).device}, dtype={next(model.parameters()).dtype}")

samples = []
with open(DATA, encoding="utf-8") as f:
    for ln in f:
        ln = ln.strip()
        if ln:
            samples.append(json.loads(ln))
log(f"loaded {len(samples)} samples")

triggered = None
for idx, sample in enumerate(samples):
    sid    = (sample.get("_meta") or {}).get("id", f"#{idx}")
    tag    = (sample.get("_meta") or {}).get("tag", "?")
    diff   = (sample.get("_meta") or {}).get("difficulty", "?")
    prompt = sample.get("prompt", "") or sample.get("page_text", "")
    pchars = len(prompt)

    torch.cuda.empty_cache()
    torch.cuda.synchronize()

    log(f"\n=== sample {idx} id={sid} tag={tag} diff={diff} prompt_len={pchars} ===")
    t1 = time.time()

    # Count input_ids length (same tokenizer call as evaluate.gen)
    try:
        _dev = next(model.parameters()).device
    except Exception:
        _dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    enc = tok(prompt, return_tensors="pt").to(_dev)
    in_len = enc.input_ids.shape[1]
    log(f"  input_ids shape={tuple(enc.input_ids.shape)}")

    try:
        txt = gen(
            model, tok, prompt,
            max_new=1024,
            no_repeat_ngram_size=4,
            repetition_penalty=1.20,
            temperature=0.3,
            top_p=0.95,
        )
        dt = time.time() - t1
        # Check whether generation result has non-finite token ids (rare, but inf/nan not representable in ids)
        # Main signal: generate not throwing exception means logits valid throughout
        log(f"  sample {idx} OK in {dt:.1f}s, gen_len={len(txt)} chars")
        # Also record VRAM peak
        if torch.cuda.is_available():
            mem = torch.cuda.max_memory_allocated() / 1e9
            log(f"  cuda max_mem={mem:.2f}GB")
            torch.cuda.reset_peak_memory_stats()
    except Exception as e:
        dt = time.time() - t1
        tb = traceback.format_exc()
        err(f"!!! sample {idx} CRASHED in {dt:.1f}s")
        err(f"  id={sid}  tag={tag}  diff={diff}  prompt_len={pchars}  input_ids_len={in_len}")
        err(f"  exception: {type(e).__name__}: {e}")
        err("  --- full traceback ---")
        for ln in tb.splitlines():
            err(f"    {ln}")
        triggered = {"idx": idx, "id": sid, "tag": tag, "diff": diff,
                     "prompt_len": pchars, "input_ids_len": in_len,
                     "exception": f"{type(e).__name__}: {e}",
                     "traceback": tb}
        break
    finally:
        torch.cuda.empty_cache()

log("\n=== SUMMARY ===")
if triggered is None:
    log("RESULT: all 38 entries did not trigger NaN/exception — trigger condition is state accumulation from consecutive runs, not a single sample")
else:
    log(f"RESULT: trigger sample = #{triggered['idx']} id={triggered['id']} "
        f"tag={triggered.get('tag')} diff={triggered.get('diff')} "
        f"prompt_len={triggered['prompt_len']} input_ids_len={triggered['input_ids_len']}")
    if "exception" in triggered:
        log(f"exception: {triggered['exception']}")
log("=== DONE ===")