import torch, sys
from transformers import AutoModelForCausalLM, AutoTokenizer
base = "/home/bwang/.cache/huggingface/hub/models--Qwen--Qwen2.5-7B-Instruct/snapshots/main"
print("CUDA available:", torch.cuda.is_available(), "| device cap:", torch.cuda.get_device_capability(0))
print("loading tokenizer...")
tok = AutoTokenizer.from_pretrained(base)
print("loading model fp16...")
model = AutoModelForCausalLM.from_pretrained(base, torch_dtype=torch.float16).to("cuda:0")
print("model loaded | params:", round(model.num_parameters()/1e9, 2), "B | VRAM:", round(torch.cuda.memory_allocated()/1e9, 2), "GB")
inp = tok("test publication audit", return_tensors="pt").to("cuda:0")
with torch.no_grad():
    out = model(**inp)
print("forward OK | logits:", tuple(out.logits.shape))
print("SMOKE_TEST_PASS")