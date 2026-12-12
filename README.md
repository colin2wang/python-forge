# Forge

![Python](https://img.shields.io/badge/Python-3.13%2B-3776AB?logo=python&logoColor=white) ![uv](https://img.shields.io/badge/uv-DECF58?logo=astral&logoColor=white)

**Forge** is an autonomous train → evaluate → audit Agent framework for LoRA fine-tuning, designed to run 24×7 on a single GPU machine. It is based on the Google ADK LoopAgent design (without the `google-adk` SDK dependency) and orchestrates a full self-improving loop on a systemd timer:

```
sense → experience → diagnose → plan → train → evaluate → decide → learn → notify
```

```mermaid
flowchart TD
    START([systemd timer triggers cycle]) --> LOCK{"Loop lock free?<br/>(~/.forge/.loop.lock)"}
    LOCK -- no --> EXIT_LOCK[Exit: another loop running]
    LOCK -- yes --> PRE{"Preconditions pass?"}
    PRE -- no --> FAILCOUNT[Increment consecutive_failures<br/>return precondition_blocked]
    PRE -- yes --> SENSE["Sense — 6 ecosystem probes<br/>GPU / data / model / training / external / goal"]
    SENSE --> COLLECT["CollectAgent — data gap check<br/>crawl → dedup → audit → copyright → clean → index"]
    COLLECT --> TRAIN["TrainAgent — safety gates<br/>VRAM / data volume / conflict / failure rate"]
    TRAIN -- gates pass --> RUN["QLoRA / full-finetune training<br/>systemd-run subprocess + watchdog<br/>warm-start resume from latest checkpoint"]
    TRAIN -- gates fail --> SKIP[Skip training this cycle]
    RUN --> EVAL["Evaluate — L1 pattern rules<br/>L2 LLM-judge / L3 cross battles"]
    EVAL --> DECIDE{"Decide — goal met?"}
    DECIDE -- yes --> LEARN["Learn — persist results & lessons<br/>to experience.db"]
    DECIDE -- no --> ADJUST["Adjust / rollback /<br/>escalate to human after 4 no-progress"]
    ADJUST --> LEARN
    LEARN --> NOTIFY["Notify — Feishu webhook cards<br/>silent on success, escalate on anomaly"]
    SKIP --> NOTIFY
    NOTIFY --> PERSIST[Persist last_run status<br/>release lock, end cycle]
```

## How It Works

1. **Sense** — 6 probes collect the training ecosystem snapshot: GPU (nvidia-smi / torch fallback), data freshness, production model (Ollama), training process state, external services, and goal gap.
2. **Diagnose** — dual-path diagnosis: an LLM (DeepSeek / local Ollama) with a rule-engine `degrade()` fallback when the LLM is unreachable.
3. **Plan** — a GPU adaptive engine (`gpu_advisor`) reads `gpu_profiles.yaml` and recommends base model / quantization / LoRA rank / batch size, cross-validated against a community-verified VRAM estimation table; a `slm_trainer` planner produces full training-plan dicts.
4. **Train** — real QLoRA / full-finetune training in an isolated subprocess (systemd-run scope) with PID locks, a watchdog, daily training caps, warm-start resume from the latest checkpoint, and data-hash drift gates.
5. **Evaluate** — three-level evaluation: L1 pattern rules (30 rules), L2 LLM-judge scoring, L3 four-model cross battles; deploy requires L2/L3 confirmation.
6. **Decide** — post-training decision tree: target met → done, regression → rollback, 4 consecutive no-progress adjustments → escalate to a human.
7. **Learn** — training results and lessons are persisted to `experience.db` for future warm-start retrieval.
8. **Notify** — Feishu webhook cards with a JSONL history fallback; success is silent, anomalies escalate.

## Safety Gates

Before any training runs, four gates are checked (fail-closed on gate errors):

| Gate | Purpose |
|---|---|
| VRAM | available VRAM ≥ recommended × safety ratio |
| Data volume | indexed training samples ≥ threshold |
| Conflict | no other training process holding the PID lock |
| Failure rate | consecutive-failure and oscillation (flapping) detection |

Deploy is guarded by an additional canary gate: score threshold, regression-vs-baseline check, and Ollama reachability.

## Project Layout

```
src/forge/
├── agent.py            # main LoopAgent — 8-step pipeline + multi-agent delegation
├── agents/             # React sub-agents: Collect / Train / Audit
├── core/               # session state, persistent state, notify, metric registry
├── gates/              # safety gates: vram, data_volume, conflict, failure_rate, deploy
├── senses/             # 6 ecosystem probes (gpu, data, model, training, external, goal)
├── think/              # diagnose, plan, decide, evaluate, experience, learn, gpu_advisor
├── skills/             # training / collection / deployment skills
│   ├── stages/         # crawl → dedup → audit → copyright → clean → index pipeline
│   ├── metrics/        # LLM judges (DeepSeek/MiniMax/MiMo) and eval metrics
│   ├── evaluate/       # lm-eval runners and custom benchmarks
│   └── slm_trainer/    # SLM training plan generator
└── scripts/            # CLI entry points and ops scripts
```

## Installation

Requires Python 3.13+ and [uv](https://docs.astral.sh/uv/).

```bash
# core (config parsing only)
uv sync

# with data-crawling extras
uv sync --extra crawl

# with training stack (GPU server)
uv sync --extra train --extra http
```

## Usage

```bash
# full inspection loop (notify enabled)
python -m forge.scripts.forge

# sense layer only (probe verification)
python -m forge.scripts.forge --sense-only

# dry run — full loop without notifications
python -m forge.scripts.forge --dry-run

# dependency self-check for real training
python -m forge.skills._train_subprocess --check-deps
```

Installed console scripts (after `uv sync`):

- `forge` — run the main agent loop
- `forge-evaluate` — run checkpoint evaluation

## Configuration

Runtime configuration lives under `~/.forge/` (all paths expanduser-resolved, no machine-specific hardcoding):

| Path | Purpose |
|---|---|
| `~/.forge/config/agent.yaml` | agent loop config, default goal path |
| `~/.forge/config/goals/*.yaml` | training goals (targets, thresholds, data requirements) |
| `~/.forge/config/gpu_profiles.yaml` | per-GPU training profiles and VRAM estimates |
| `~/.forge/config/services.yaml` | gate thresholds (vram ratio, daily limits, escalation) |
| `~/.forge/checkpoints/` | training checkpoints, `latest` symlink, `last_run.txt` |
| `~/.forge/data/training/` | crawl → dedup → audit → clean → index pipeline data |
| `~/.forge/experience.db` | training experience store (SQLite) |
| `~/.forge/persistent_state.json` | cross-cycle state (flapping detection, daily caps) |

## Key Design Rules

- **Fail-soft everywhere** — every I/O path is wrapped in try/except; a single failing probe, gate, or skill never crashes the loop.
- **Atomic writes** — state and checkpoints use `.tmp` + `os.replace` to avoid half-written state.
- **Single source of truth** — `latest` symlink + `last_run.txt` + `metrics.json` `dataset_hash` keep warm-start consistent; data-hash drift forces a fresh retrain.
- **Overfit guard** — in-flight loss monitoring (`live_loss.json`), early stopping on eval loss, parent-process watchdog, and warm-start refusal when the parent checkpoint is already overfit.
- **Degraded mode** — LLM unreachable → rule-engine diagnosis; Feishu unconfigured → local alert log + history fallback.
