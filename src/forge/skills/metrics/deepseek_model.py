"""skills/metrics/deepseek_model.py — DeepSeek time-of-day model selector.

Off-peak pricing (effective 2026-08-17, Beijing time):
  Peak: 9:00-12:00, 14:00-18:00 (weekdays) -> use flash to save money
  Off-peak: 18:00-next day 9:00, 12:00-14:00, weekends -> use pro
"""
from __future__ import annotations
from datetime import datetime
from zoneinfo import ZoneInfo

_BJ = ZoneInfo("Asia/Shanghai")
PRO = "deepseek-v4-pro"
FLASH = "deepseek-v4-flash"


def get_deepseek_model(now: datetime | None = None) -> str:
    """Return the DeepSeek model name for the current time period. Peak -> flash, off-peak -> pro."""
    dt = (now or datetime.now(_BJ)).astimezone(_BJ)
    hour = dt.hour
    weekday = dt.weekday()  # 0=Monday ... 5=Saturday 6=Sunday
    is_weekend = weekday >= 5
    is_offpeak = is_weekend or (hour >= 18 or hour < 9) or (12 <= hour < 14)
    return PRO if is_offpeak else FLASH