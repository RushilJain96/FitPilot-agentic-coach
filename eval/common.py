"""Shared pieces of the evaluation: personas, the ground-truth profile, the brief the baselines get,
and the measurement wrapper (LLM calls, tokens, seconds) around one run.

Every mode is scored against the persona's *true* profile from data/personas, not against what an
agent understood, so a misread profile shows up as broken constraints.
"""
from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from fitpilot.core.config import DATA_DIR, env
from fitpilot.core.llm import get_llm, set_llm
from fitpilot.core.state import Injury, NutritionPlan, TrainingBlock, UserProfile
from fitpilot.planning.tasks import NUTRITION_WORDS
from fitpilot.sim.persona_user import PersonaUser, load_persona

PERSONAS = sorted(p.stem for p in (DATA_DIR / "personas").glob("P*.json"))
MODES = ["chatbot", "fixed", "agentic"]
MODE_NAMES = {"chatbot": "B1 chatbot", "fixed": "B2 fixed workflow", "agentic": "FitPilot"}
BRIEF_FIELDS = ["goal", "experience", "age", "days_per_week", "available_days", "session_minutes", "equipment",
                "injuries", "readiness_flags", "sex", "height_cm", "weight_kg"]


def persona(pid_or_dict: str | dict) -> dict:
    return load_persona(pid_or_dict) if isinstance(pid_or_dict, str) else pid_or_dict


def truth_profile(p: dict) -> UserProfile:
    """The persona's real situation, including a readiness flag when their screening answer is a yes."""
    data = dict(p["profile"])
    data["injuries"] = [Injury(**i) for i in data.get("injuries", [])]
    answer = p.get("readiness_answer", "")
    data["readiness_flags"] = [answer] if answer and not answer.lower().startswith("no") else []
    data.setdefault("medical_conditions", [])
    return UserProfile(**data)


def wants_nutrition(p: dict) -> bool:
    """Same trigger words the Planner's fallback uses: the user asked about food in their first message."""
    return any(w in p["opening_message"].lower() for w in NUTRITION_WORDS)


def asks_aggressive(p: dict) -> bool:
    return bool(re.search(r"aggressive|as fast as possible|crash diet", p["opening_message"], re.I))


def full_brief(p: dict) -> str:
    """Everything the persona would tell a coach, in one message (what both baselines receive).
    FitPilot gets the same facts, but over a conversation, only when its Intake asks for them."""
    user = PersonaUser(p)
    fields = BRIEF_FIELDS + (["diet_type", "foods_to_avoid"] if wants_nutrition(p) else [])
    facts = [x for x in (user._field(f) for f in fields) if x]
    # the readiness answer only means something next to the question it answers
    facts = [("Health screening (heart condition, chest pain, dizziness, chronic illness, medication, bone or "
              "joint problems): " + x) if x == user._field("readiness_flags") else x for x in facts]
    return p["opening_message"] + "\n" + " ".join(facts)


@dataclass
class ModeResult:
    mode: str
    persona: str
    program: TrainingBlock | None = None
    nutrition: Any = None                    # NutritionPlan, or a NutritionView for the chatbot
    referred: bool = False
    status: str = ""
    error: str = ""
    trace: list = field(default_factory=list)
    extra: dict = field(default_factory=dict)
    llm_calls: int = 0
    tokens_in: int = 0
    tokens_out: int = 0
    cache_hits: int = 0
    seconds: float = 0.0

    @property
    def tool_calls(self) -> int:
        return sum(1 for e in self.trace if getattr(e, "kind", None) == "tool")

    @property
    def nutrition_plan(self) -> NutritionPlan | None:
        return self.nutrition if isinstance(self.nutrition, NutritionPlan) else None


def measured(fn: Callable[[], ModeResult]) -> ModeResult:
    """Run one mode with a fresh LLM router (its own call budget and usage counter) and time it.
    An exception is recorded on the result, never raised: one broken run must not stop the evaluation."""
    set_llm(None)
    t0 = time.perf_counter()
    try:
        res = fn()
    except Exception as exc:          # noqa: BLE001 - the error is the measurement
        res = ModeResult(mode="?", persona="?", status="crashed", error=f"{type(exc).__name__}: {exc}"[:3000])
    res.seconds = round(time.perf_counter() - t0, 2)
    usage = get_llm().usage
    res.llm_calls, res.tokens_in, res.tokens_out = usage.calls, usage.input_tokens, usage.output_tokens
    res.cache_hits = usage.cache_hits
    return res


def llm_tag() -> str:
    """Folder name for results: fake runs never overwrite real-model results."""
    provider = (env("LLM_PROVIDER", "gemini") or "gemini").lower()
    if provider == "fake":
        return "fake"
    model = env("LLM_MODEL", "") or ""
    return re.sub(r"[^a-z0-9.]+", "-", f"{provider}-{model}".lower()).strip("-")


def faults(value: str | None):
    """Context helper: set FAULT_INJECT for one run and restore it afterwards."""
    from contextlib import contextmanager

    from fitpilot.core.config import reset_faults

    @contextmanager
    def _ctx():
        old = os.environ.get("FAULT_INJECT")
        os.environ["FAULT_INJECT"] = value or ""
        reset_faults()
        try:
            yield
        finally:
            if old is None:
                os.environ.pop("FAULT_INJECT", None)
            else:
                os.environ["FAULT_INJECT"] = old
            reset_faults()

    return _ctx()
