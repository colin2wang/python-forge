"""FSDP multi-GPU training entry — launched by torchrun on each process, reads stdin payload and calls _do_real_training."""
import sys, json, os, logging
sys.path.insert(0, "/home/bwang/.forge")
logging.basicConfig(level=logging.INFO)
from forge.skills._train_subprocess import _do_real_training

def main():
    """Entry: prefer file payload (torchrun does not forward stdin), fallback stdin."""
    # Prefer reading file (torchrun does not forward stdin), fallback stdin (single-GPU path / debug)
    _pf = os.environ.get("FORGE_PAYLOAD_FILE")
    if _pf and os.path.isfile(_pf):
        with open(_pf, "r", encoding="utf-8") as f:
            p = json.load(f)
        logging.info(f"loaded payload from file {_pf}")
    else:
        p = json.loads(sys.stdin.read())
        logging.info("loaded payload from stdin (fallback)")
    _do_real_training(p)

if __name__ == "__main__":
    main()