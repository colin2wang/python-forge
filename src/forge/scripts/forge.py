#!/usr/bin/env python3
"""
forge.py — Forge Agent entry point

Autonomous LoRA training Agent deployed on GPU server.
Triggered by systemd timer (30min) for one full loop:
  sense -> experience -> diagnose -> plan -> train -> evaluate -> decide -> learn -> notify

Scope:
  - LoopAgent framework
  - state (session + persistent)
  - systemd timer
  - 6-probe interface signatures (only GPU actually runs)
  - think / skills / gates module placeholders

Degraded mode:
  - LLM unreachable -> degrade() fallback
  - Feishu not configured -> write_history fallback

Usage:
    python ~/.forge/forge.py                   # full inspection (notify OK)
    python ~/.forge/forge.py --sense-only      # run sense layer only (for verification)
    python ~/.forge/forge.py --dry-run         # simulate, no Feishu notification (for verification)
    python ~/.forge/forge.py --version         # version number
"""

import argparse
import json
import logging
import sys
import os

# Compatibility: allow invocation from any directory
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from forge.agent import ForgeAgent  # noqa: E402
import forge.core.notify as notify  # noqa: E402

__version__ = "0.4.0-p3+deploy"

logger = logging.getLogger("forge")


def setup_logging():
    """Configure logging for Forge Agent."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
    )


def run_sense_only():
    """Verification mode: run sense layer only + print GPU status + write team_health."""
    agent = ForgeAgent()
    status = agent.sense()
    agent.write_health_report()

    # Print for systemd journal
    print(json.dumps(status, indent=2, ensure_ascii=False))
    print(f"\n[OK] Health report: {agent.health_report_path}")
    return 0


def run_full(dry_run: bool = False):
    """Full loop: sense -> diagnose -> write_health -> (notify if not dry_run)."""
    agent = ForgeAgent()
    exit_reason = agent.run_loop()

    agent.write_health_report()

    # Skip notify in dry-run mode
    if not dry_run:
        agent.notify()

    print(json.dumps({
        "exit_reason": exit_reason,
        "degraded": agent.session.get("degraded", False),
        "state_phase": agent.session.get("state_phase"),
        "status_summary": agent.session.status_summary,
        "version": __version__,
    }, indent=2, ensure_ascii=False))
    return 0


def main():
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Forge — autonomous LoRA training Agent (skeleton)",
    )
    parser.add_argument("--sense-only", action="store_true",
                        help="run sense layer only (for verifying senses/gpu.py)")
    parser.add_argument("--dry-run", action="store_true",
                        help="simulate full loop, no Feishu notification")
    parser.add_argument("--version", action="version",
                        version=f"forge {__version__}")
    args = parser.parse_args()

    setup_logging()

    try:
        if args.sense_only:
            return run_sense_only()
        return run_full(dry_run=args.dry_run)
    except Exception as e:
        logger.error(f"FATAL: {e}", exc_info=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())