import sys, json
sys.path.insert(0, "/home/bwang/forge")
from forge.skills._train_subprocess import _do_real_training

payload = {
    "plan": {
        "base_model": "/home/bwang/.cache/huggingface/hub/models--Qwen--Qwen2.5-7B-Instruct/snapshots/main",
        "training_method": "full_finetune",
        "full_optim": "adamw_torch",
        "lr": 2e-5,
        "epochs": 1,
        "batch_size": 1,
        "grad_accum": 2,
        "max_len": 2048,
        "weight_decay": 0.01,
        "warmup_ratio": 0.1,
    },
    "run_id": "fsdp-test-1",
    "checkpoint_dir": "/home/bwang/forge/checkpoints",
    "log_path": "/home/bwang/forge/fsdp-test.log",
    "training_data_path": "/tmp/test_pr.jsonl",
}
_do_real_training(payload)
print("FSDP_TRAIN_DONE")
