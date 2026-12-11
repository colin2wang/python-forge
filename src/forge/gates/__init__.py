"""Forge Gates — safety gates + self-repair (PRD §3.7)

Gate list:
    - vram        : GPU VRAM headroom check
    - failure_rate : consecutive failure rate check
    - data_volume  : training data volume check
    - conflict     : training process conflict check
    - deploy     : deploy canary check
"""

from .vram import check as check_vram
from .failure_rate import check as check_failure_rate
from .data_volume import check as check_data_volume
from .conflict import check as check_conflict
from .deploy import check as check_deploy

__all__ = [
    "check_vram",
    "check_failure_rate",
    "check_data_volume",
    "check_conflict",
    "check_deploy",
]