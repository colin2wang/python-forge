"""skills/stages — 5-stage data pipeline (Phase 1 P0: local_file -> dedup -> audit -> clean -> index)

Each stage is isolated in its own try/except (POSTMORTEM #4) and returns
a unified dict structure.
"""

from .crawl_stage import run as crawl
from .dedup_stage import run as dedup
from .audit_stage import run as audit
from .clean_stage import run as clean
from .index_stage import run as index

__all__ = ["crawl", "dedup", "audit", "clean", "index"]
