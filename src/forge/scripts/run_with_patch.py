import sys
import importlib

# Pre-load builder, patch installed_cuda_version
import deepspeed.ops.op_builder.builder as _b
def _patched(name=""):
    """DeepSpeed installed_cuda_version replacement: derive the version tuple from torch."""
    import torch
    v = torch.version.cuda
    return (int(v.split(".")[0]), int(v.split(".")[1]))
_b.installed_cuda_version = _patched

# Also patch all modules that import installed_cuda_version (8 files including fp_quantizer)
_BUGGY_OPS_MODULES = [
    "deepspeed.ops.op_builder.fp_quantizer",
    "deepspeed.ops.op_builder.inference_core_ops",
    "deepspeed.ops.op_builder.inference_cutlass_builder",
    "deepspeed.ops.op_builder.evoformer_attn",
    "deepspeed.ops.op_builder.ragged_ops",
    "deepspeed.ops.op_builder.ragged_utils",
    "deepspeed.ops.op_builder.spatial_inference",
    "deepspeed.ops.op_builder.transformer_inference",
]
for mod_name in _BUGGY_OPS_MODULES:
    if mod_name not in sys.modules:
        try:
            m = importlib.import_module(mod_name)
            m.installed_cuda_version = _patched
            print(f"[patch] {mod_name}: patched", flush=True)
        except Exception as e:
            print(f"[patch] {mod_name}: skipped ({type(e).__name__})", flush=True)

# Now import deepspeed
import deepspeed
print(f"[patch] deepspeed version={deepspeed.__version__}", flush=True)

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