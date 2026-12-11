"""
fix_adapter_model_type.py — one-time sweep to remove the extra `model_type` field from LoRA adapter_config.json.

Root cause (Forge Spec27b):
  A previous spec tried to add `model_type: qwen2` to adapter_config.json to fix "Unrecognized model" errors.
  This field is **not** a valid peft LoraConfig field (defined via @dataclass with fixed fields).
  When PeftConfig.from_pretrained reads adapter_config.json, it passes all keys as kwargs to LoraConfig,
  and the extra `model_type` triggers `TypeError: LoraConfig.__init__() got an unexpected keyword argument`.

Correct approach:
  evaluate.py uses `AutoModelForCausalLM.from_pretrained(base) + PeftModel.from_pretrained(base, adapter)`
  chain, where peft internally uses base.config.model_type, so adapter_config.json does not need model_type.

This sweep:
  - traverses ~/.forge/checkpoints/**/adapter_config.json
  - only removes model_type field when peft_type == "LORA"
  - keeps .bak backup, writes new content
  - dry-run (--dry-run) previews which files would be changed
"""
import argparse
import json
import os
import sys

CHECKPOINTS_ROOT = os.path.expanduser("~/.forge/checkpoints")


def sweep(dry_run: bool = False, only_path: str = None) -> dict:
    """Returns {'scanned': int, 'cleaned': int, 'skipped': int, 'errors': [(p, msg)]}"""
    scanned = cleaned = skipped = 0
    errors = []
    only_path = os.path.expanduser(only_path) if only_path else None
    for root, _, files in os.walk(CHECKPOINTS_ROOT):
        for f in files:
            if f != "adapter_config.json":
                continue
            p = os.path.join(root, f)
            if only_path and p != only_path:
                continue
            scanned += 1
            try:
                d = json.load(open(p, encoding="utf-8"))
            except Exception as e:
                errors.append((p, f"json load: {e}"))
                continue
            # Only clean model_type from Lora adapter; other peft_type untouched (avoid false positives)
            if d.get("peft_type") != "LORA":
                skipped += 1
                continue
            mt = d.get("model_type", None)
            if mt is None:
                skipped += 1
                continue
            # Has model_type, prepare to clean
            print(f"  [{'DRY' if dry_run else 'CLEAN'}] {p}  (peft_type=LORA, model_type={mt!r})")
            if not dry_run:
                bak = p + ".bak-pre-modeltype-strip"
                if not os.path.isfile(bak):
                    import shutil
                    shutil.copy2(p, bak)
                d.pop("model_type", None)
                with open(p, "w", encoding="utf-8") as fp:
                    json.dump(d, fp, ensure_ascii=False, indent=2)
                    fp.write("\n")
            cleaned += 1
    return {"scanned": scanned, "cleaned": cleaned, "skipped": skipped, "errors": errors}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="preview only, no real changes")
    ap.add_argument("--only", default=None, help="process a single file only")
    args = ap.parse_args()
    print(f"=== fix_adapter_model_type.py dry_run={args.dry_run} only={args.only} ===")
    r = sweep(dry_run=args.dry_run, only_path=args.only)
    print(f"\nscanned={r['scanned']} cleaned={r['cleaned']} skipped={r['skipped']} errors={len(r['errors'])}")
    for p, msg in r["errors"]:
        print(f"  ERR {p}: {msg}")