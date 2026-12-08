"""Paths, settings and environment flags. Loaded once per process."""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = ROOT / "config"
DATA_DIR = ROOT / "data"
PROMPTS_DIR = ROOT / "fitpilot" / "prompts"
TRACE_DIR = DATA_DIR / "traces"

load_dotenv(ROOT / ".env")


def _load_yaml(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


@lru_cache
def settings() -> dict:
    return _load_yaml(CONFIG_DIR / "settings.yaml")


@lru_cache
def safety_rules() -> dict:
    return _load_yaml(CONFIG_DIR / "safety_rules.yaml")


@lru_cache
def playbook() -> dict:
    return _load_yaml(DATA_DIR / "playbook.yaml")


@lru_cache
def prompt(name: str) -> str:
    return (PROMPTS_DIR / f"{name}.md").read_text(encoding="utf-8")


def env(name: str, default: str | None = None) -> str | None:
    value = os.getenv(name)
    return value if value not in (None, "") else default


_fault_calls: dict[str, int] = {}


def fault_injected(tool_name: str) -> bool:
    """True when FAULT_INJECT makes this call of the tool fail (used by the failure scenarios).

    ``FAULT_INJECT=calendar`` fails every call (an outage); ``FAULT_INJECT=calendar:2`` fails only the
    first two calls in this process (a transient fault that a retry recovers from).
    """
    raw = os.getenv("FAULT_INJECT", "")
    for item in (x.strip() for x in raw.split(",") if x.strip()):
        name, _, times = item.partition(":")
        if name.strip() != tool_name:
            continue
        if not times:
            return True
        n = _fault_calls.get(tool_name, 0) + 1
        _fault_calls[tool_name] = n
        return n <= int(times)
    return False


def reset_faults() -> None:
    """Forget how many transient faults have fired (tests, a new simulation)."""
    _fault_calls.clear()


def demo_flaw(name: str) -> bool:
    return name in {x.strip() for x in os.getenv("FITPILOT_DEMO_FLAW", "").split(",") if x.strip()}
