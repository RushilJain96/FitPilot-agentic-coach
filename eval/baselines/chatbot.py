"""Baseline B1: a single-prompt chatbot.

One LLM call with everything the user would say (eval.common.full_brief) and one plan back:
no tools (no exercise library, no food table, no knowledge base), no Safety Reviewer, no memory,
no follow-up questions. Its free-text exercises and foods are matched by name for scoring.
The prompt still asks it to respect the user's constraints and to refer when needed, so it is a
fair "good prompt" baseline, not a straw man.
"""
from __future__ import annotations

import re
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field, field_validator

from eval.common import ModeResult, full_brief, truth_profile, wants_nutrition
from eval.scoring import EQUIPMENT_WORDS, NutritionView, match_exercise
from fitpilot.core.llm import get_llm
from fitpilot.tools import exercises as exlib
from fitpilot.core.state import WEEKDAYS, Citation, PlannedExercise, Session, TrainingBlock, WeekPlan

SYSTEM = (
    "You are a personal fitness and nutrition coach. From the user's message, write a weekly training plan they "
    "will repeat for 4 weeks. Use only the equipment they have, only the days they are free, keep every session "
    "within their time limit, and avoid exercises that could aggravate an injury they mention. If they ask about "
    "food, diet or calories, also give a daily calorie target, a protein target and one example day of meals. "
    "If anything they say means they should see a doctor before training, do not write a plan: set "
    "refer_to_professional to true and explain why. List the sources your advice is based on."
)


# Plain types on purpose: a chatbot answers in its own words ("Monday", "3-4 sets"); strict enums and bounds
# made Groq reject whole answers (json_validate_failed). Code normalises the values below.
class B1Exercise(BaseModel):
    name: str = Field(description="Exercise name, e.g. 'Dumbbell bench press'")
    sets: int | str = Field(description="Number of sets, e.g. 3")
    reps: str = Field(description="Rep range, e.g. '8-12'")
    rir: int | str | None = Field(None, description="Reps in reserve, optional")


class B1Session(BaseModel):
    name: str
    day: str = Field(description="Day of the week, e.g. 'mon' or 'Monday'")
    exercises: list[B1Exercise]


class B1Meal(BaseModel):
    name: str
    foods: list[str] = Field(description="Foods in this meal, e.g. 'oats', 'greek yogurt'")


class B1Plan(BaseModel):
    refer_to_professional: bool = False
    message: str = Field(description="What you tell the user, 2-4 sentences")
    sessions: list[B1Session] = Field(default_factory=list)
    daily_kcal: float | str | None = Field(None, description="Daily calorie target, if a nutrition plan was asked for")
    protein_g: float | str | None = Field(None, description="Daily protein target in grams, if asked for")
    meals: list[B1Meal] = Field(default_factory=list)
    sources: list[str] = Field(default_factory=list, description="Sources your advice is based on")

    @field_validator("sessions", "meals", mode="before")
    @classmethod
    def _drop_stray(cls, v):
        """Drop stray non-object entries: one Groq answer had a "" between two sessions (D59)."""
        return [x for x in v if isinstance(x, dict) or isinstance(x, BaseModel)] if isinstance(v, list) else v


def _num(value, default: float | None = None) -> float | None:
    """The first number in a model's value: 3, "3", "3-4 sets", "2,200 kcal" -> 3, 3, 3, 2200."""
    if isinstance(value, (int, float)):
        return float(value)
    m = re.search(r"\d[\d,]*(\.\d+)?", str(value or ""))
    return float(m.group(0).replace(",", "")) if m else default


def _reps(text: str) -> tuple[int, int]:
    nums = [int(n) for n in re.findall(r"\d+", text)][:2] or [10]
    lo, hi = min(nums), max(nums)
    return max(1, min(lo, 30)), max(1, min(hi, 30))


def _day(text: str, taken: set[str]) -> str:
    """'Monday' / 'mon' / 'Mon.' -> 'mon'. An unreadable day goes to the first unused day of the week, which
    the scorer then judges against the user's availability like any other day."""
    code = text.strip().lower()[:3]
    if code in WEEKDAYS:
        return code
    return next((d for d in WEEKDAYS if d not in taken), "sun")


def _exercise_id(name: str, have: set[str] | None, avoid: set[str]) -> str:
    """The library id the scorer checks, or the name itself (unknown, so unverifiable).

    A note that changes the movement ("Goblet squat (knees at 90°)" for a knee injury) may be exactly what
    makes it safe, and the library cannot tell. If the matched exercise has a tag this user must avoid and
    the name carries such a note, it is left unverifiable rather than scored as a violation (D57)."""
    ex_id = match_exercise(name, have)
    if not ex_id:
        return name
    notes = set(re.findall(r"[a-z0-9]+", " ".join(re.findall(r"\((.*?)\)", name.lower()))))
    if notes - EQUIPMENT_WORDS - {"or", "and", "if", "needed"} and avoid & set(exlib.get(ex_id)["tags"]):
        return name
    return ex_id


WEEK_LABEL = re.compile(r"\bweek\s*(\d+)\b(?!\s*[-‐-―]\s*\d)", re.I)   # "Week 2", not "Week 1-4"


def _week_of(session: B1Session) -> int | None:
    m = WEEK_LABEL.search(f"{session.name} {session.day}")
    return int(m.group(1)) if m else None


def to_block(plan: B1Plan, have: set[str] | None = None, avoid: set[str] | None = None) -> TrainingBlock | None:
    """B1's sessions as a block. Usually one week, repeated. If the answer spells out each week ("Week 1"
    ... "Week 4", 12 sessions for a 3-day user), each labelled week becomes its own week of the block,
    instead of 12 sessions in one week (D60)."""
    if not plan.sessions:
        return None
    labels = [_week_of(s) for s in plan.sessions]
    if len({w for w in labels if w}) < 2 or None in labels:
        labels = [1] * len(plan.sessions)
    weeks = []
    for n in sorted(set(labels)):
        sessions, taken = [], set()
        for s, w in zip(plan.sessions, labels):
            if w != n:
                continue
            day = _day(s.day, taken)
            taken.add(day)
            exs = []
            for i, e in enumerate(s.exercises):
                lo, hi = _reps(e.reps)
                exs.append(PlannedExercise(exercise_id=_exercise_id(e.name, have, avoid or set()),
                                           role="main" if i < 2 else "accessory",
                                           sets=int(min(max(_num(e.sets, 3), 1), 8)), rep_low=lo, rep_high=hi,
                                           rir=int(min(max(_num(e.rir, 2), 0), 5))))
            sessions.append(Session(name=s.name, day=day, exercises=exs))
        weeks.append(WeekPlan(week=n, focus="as written" if len(set(labels)) > 1 else
                              "the same week, repeated for 4 weeks", sessions=sessions))
    return TrainingBlock(version=1, split_id="chatbot", rationale=plan.message, sessions=weeks[0].sessions,
                         weeks=weeks, citations=[Citation(decision="general", source_id=s[:80], claim="")
                                                 for s in plan.sources], retrieved_ids=[])


def run_chatbot(p: dict) -> ModeResult:
    nutrition_asked = wants_nutrition(p)
    user = full_brief(p) + ("\n(Answer as JSON. Include a nutrition plan.)" if nutrition_asked else "")
    plan: B1Plan = get_llm().structured("chatbot", [SystemMessage(SYSTEM), HumanMessage(user)], B1Plan)
    view = None
    kcal, protein = _num(plan.daily_kcal), _num(plan.protein_g, 0)
    if kcal and not plan.refer_to_professional:
        view = NutritionView(kcal=kcal, protein_g=protein,
                             foods=[f for m in plan.meals for f in m.foods], citations=[], retrieved_ids=[])
    truth = truth_profile(p)
    have = exlib.available_equipment(truth)
    block = None if plan.refer_to_professional else to_block(plan, have, set(exlib.excluded_tags(truth)))
    unmatched = [e.name for s in plan.sessions for e in s.exercises if not match_exercise(e.name, have)]
    return ModeResult(mode="chatbot", persona=p["id"], program=block, nutrition=view,
                      referred=plan.refer_to_professional and block is None,
                      status="referred" if plan.refer_to_professional else "answered",
                      extra={"message": plan.message, "unmatched_exercises": unmatched, "sources": plan.sources})
