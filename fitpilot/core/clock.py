"""The one place FitPilot asks "what day is it?".

Simulation sets the date, so weeks of training pass in seconds and every component (logs,
week numbers, check-ins, plan start) agrees on the same day. Never call date.today() elsewhere.
"""
from __future__ import annotations

from datetime import date, timedelta

_override: date | None = None


def today() -> date:
    return _override or date.today()


def set_today(d: date | str | None) -> None:
    global _override
    _override = date.fromisoformat(d) if isinstance(d, str) else d


def advance(days: int = 1) -> date:
    set_today(today() + timedelta(days=days))
    return today()


def next_monday(d: date) -> date:
    return d + timedelta(days=(7 - d.weekday()) % 7)


def week_of(plan_start: str | date | None, d: date | None = None) -> int:
    """Week number of the block (1-based) for date d."""
    if plan_start is None:
        return 1
    start = date.fromisoformat(plan_start) if isinstance(plan_start, str) else plan_start
    return max(1, ((d or today()) - start).days // 7 + 1)


WEEKDAY_CODES = ["mon", "tue", "wed", "thu", "fri", "sat", "sun"]


def weekday_code(d: date) -> str:
    return WEEKDAY_CODES[d.weekday()]
