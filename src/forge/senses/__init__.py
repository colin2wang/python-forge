"""Forge Sense layer — training ecosystem probes (PRD §3.1)

Probe list:
    - gpu     : GPU status (nvidia-smi / torch fallback)
    - data    : training data volume + quality distribution
    - model   : production model status (ollama API)
    - training: training process runtime (PID / loss / epoch)
    - external: external services (disk / network)
    - goal    : training goal attainment
    - crash_loop_detector: crash loop detection
"""