"""Forge Think layer — diagnosis + planning + decision + evaluation + experience

Modules:
    - diagnose      : dual-path diagnosis engine (LLM + degrade rules)
    - diagnose_llm  : LLM diagnosis (DeepSeek / Ollama)
    - plan          : training plan generation (gpu_advisor + slm_trainer)
    - gpu_advisor   : GPU configuration recommendation
    - decide        : post-training decision tree
    - evaluate     : checkpoint evaluation
    - experience    : experience retrieval
    - learn         : experience recording
"""