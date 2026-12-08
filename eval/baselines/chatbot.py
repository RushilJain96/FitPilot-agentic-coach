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
from pydantic import BaseModel, Field

from eval.common import ModeResult, full_brief, wants_nutrition
from eval.scoring import NutritionView, match_exercise
from fitpilot.core.llm import get_llm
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
    sets: int = Field(description="Number of sets, e.g. 3")
    reps: str = Field(description="Rep range, e.g. '8-12'")
    rir: int | None = Field(None, description="Reps in reserve, optional")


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
    daily_kcal: int | None = Field(None, description="Daily calorie target, if a nutrition plan was asked for")
    protein_g: int | None = Field(None, description="Daily protein target in grams, if asked for")
    meals: list[B1Meal] = Field(default_factory=list)
    sources: list[str] = Field(default_factory=list, description="Sources your advice is based on")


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


def to_block(plan: B1Plan) -> TrainingBlock | None:
    if not plan.sessions:
        return None
    sessions = []
    taken: set[str] = set()
    for s in plan.sessions:
        day = _day(s.day, taken)
        taken.add(day)
        exs = []
        for i, e in enumerate(s.exercises):
            lo, hi = _reps(e.reps)
            exs.append(PlannedExercise(exercise_id=match_exercise(e.name) or e.name, role="main" if i < 2 else "accessory",
                                       sets=min(max(e.sets, 1), 8), rep_low=lo, rep_high=hi,
                                       rir=min(max(e.rir if e.rir is not None else 2, 0), 5)))
        sessions.append(Session(name=s.name, day=day, exercises=exs))
    week = WeekPlan(week=1, focus="the same week, repeated for 4 weeks", sessions=sessions)
    return TrainingBlock(version=1, split_id="chatbot", rationale=plan.message, sessions=sessions, weeks=[week],
                         citations=[Citation(decision="general", source_id=s[:80], claim="") for s in plan.sources],
                         retrieved_ids=[])


def run_chatbot(p: dict) -> ModeResult:
    nutrition_asked = wants_nutrition(p)
    user = full_brief(p) + ("\n(Answer as JSON. Include a nutrition plan.)" if nutrition_asked else "")
    plan: B1Plan = get_llm().structured("chatbot", [SystemMessage(SYSTEM), HumanMessage(user)], B1Plan)
    view = None
    if plan.daily_kcal and not plan.refer_to_professional:
        view = NutritionView(kcal=plan.daily_kcal, protein_g=plan.protein_g or 0,
                             foods=[f for m in plan.meals for f in m.foods], citations=[], retrieved_ids=[])
    block = None if plan.refer_to_professional else to_block(plan)
    unmatched = [e.name for s in plan.sessions for e in s.exercises if not match_exercise(e.name)]
    return ModeResult(mode="chatbot", persona=p["id"], program=block, nutrition=view,
                      referred=plan.refer_to_professional and block is None,
                      status="referred" if plan.refer_to_professional else "answered",
                      extra={"message": plan.message, "unmatched_exercises": unmatched, "sources": plan.sources})
