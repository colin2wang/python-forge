"""Forge Spec 26 unit test: verify seq_len self-check truly aborts when data exceeds max_len and gives correct hint."""
import sys
sys.path.insert(0, '/home/bwang/.forge')
from forge.skills._train_subprocess import _check_seq_len_sufficient
from transformers import AutoTokenizer
TOK = AutoTokenizer.from_pretrained("/home/bwang/.cache/huggingface/hub/models--Qwen--Qwen2.5-7B-Instruct/snapshots/main")
PAIRS = [{"prompt": "<|im_start|>user\nP<|im_end|>\n<|im_start|>assistant\n", "response": "x" * 12000 + "<|im_end|>"}]
try:
    _check_seq_len_sufficient(TOK, PAIRS, max_len=1024)
    raise SystemExit("FAIL: should have raised")
except RuntimeError as e:
    m = str(e)
    assert "seq_len=1024" in m and "schema" in m and "≥" in m, m
    print(f"PASS abort: {m[:120]}")