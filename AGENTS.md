# AGENTS.md — Working Guide for AI Coding Agents

## Build & Verification

- Package management uses **uv** (`uv_build` backend, src layout, module name `forge`). The system python is a Windows Store stub (exit code 49) — always use `uv run`.
- Quick check: `uv run python -m py_compile <files>`; full-environment check: `uv run --with numpy python -c "import forge.skills.stages"`.
- Heavy deps (torch/transformers/trafilatura/fasttext) are optional extras (`crawl`/`train`/`http`) and are NOT installed locally by default — verify with `uv run --with <pkg>` when touching those modules; do NOT add them to the main dependencies.
- Entry points: `forge` (main loop), `forge-evaluate`. The repo has no test framework or lint config; verification relies on `py_compile` plus direct script self-tests.

## Architecture Notes

- Main flow: `src/forge/agent.py` LoopAgent, an 8-step pipeline (sense→experience→diagnose→plan→train→evaluate→decide→learn); see README for details.
- Data pipeline lives in `src/forge/skills/stages/`: crawl → dedup → audit (L1 heuristics + L2 fastText + L3 Ollama spot check) → copyright → clean → index(SQLite). Each stage is isolated in its own try/except and returns the unified `_common.stage_result` dict — never raises.
- Goal configs in `config/goals/*.yaml` drive the whole pipeline; the index DB is written to `~/.forge/data/training/index.sqlite3`.

## Non-obvious Gotchas

- **Path convention**: the code contains many `/home/bwang/...` absolute paths targeting the Linux GPU server (fdetext01); the local machine is a Windows dev environment. Keep this convention when touching paths.
- **Chinese functional data stays untranslated**: LLM prompts (e.g. `_L3_PROMPT` in audit_l3), keyword tables (`COT_SECTION_KEYWORDS`, watermark regexes), and training-sample constants (pubaudit_rules, short-drama seeds) are functional data — preserve them when anglicizing comments.
- **Pubaudit-style data uses `normalized_hash`** as the unique key (the old `hash` field is deprecated; stay compatible with both when reading SQLite).
- **audit_stage applies a numpy≥2 compatibility monkey-patch to fasttext** (rewrites the fasttext source file at import time); understand this before changing that file's import order.
- Four safety gates run before any training (VRAM / data volume / PID lock / failure rate), all fail-closed — do not bypass them.

## Maintenance Rule

When the project structure, build/test commands, architecture boundaries, or development conventions change, update this file in the same change (replace stale statements with current facts; do not append change history). Detailed post-mortems, performance comparisons, etc. go into separate linked documents, read only when task-relevant.
