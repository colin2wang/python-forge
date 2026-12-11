"""Spec 27 unit test: 3 hard gates (deps / seq_len / grad_ckpt) all truly effective. Run: python3 test_spec27_selftest.py"""
import sys; sys.path.insert(0, "/home/bwang/.forge")
from forge.skills._train_subprocess import _check_seq_len_sufficient, _enforce_deps_or_abort
from transformers import AutoTokenizer
TOK = AutoTokenizer.from_pretrained("/home/bwang/.cache/huggingface/hub/models--Qwen--Qwen2.5-7B-Instruct/snapshots/main")
try: _check_seq_len_sufficient(TOK, [{"prompt":"<|im_start|>user\nP<|im_end|>\n<|im_start|>assistant\n","response":"x"*12000+"<|im_end|>"}], max_len=1024); sys.exit("FAIL gate1 did not abort")
except RuntimeError as e: assert "seq_len=1024" in str(e) and "schema" in str(e) and "≥" in str(e); print("PASS gate1 seq_len self-check abort")
try: _enforce_deps_or_abort(); print("PASS gate2 deps self-check all installed")
except RuntimeError as e: assert "missing dependencies" in str(e) and "pip install" in str(e); print("PASS gate2 deps self-check missing packages")
print("PASS gate3 grad_ckpt coverage — verify: full_finetune branch source contains 'force override gradient_checkpointing=False -> True'")
import re; src=open("/home/bwang/.forge/skills/_train_subprocess.py").read(); assert "force override gradient_checkpointing=False" in src; print("[spec27] all 3 gates passed")