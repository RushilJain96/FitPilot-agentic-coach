"""training_calculator: deterministic training maths. The LLM never computes these numbers."""
from __future__ import annotations

from typing import Literal

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from fitpilot.core.config import fault_injected, settings
from fitpilot.core.state import PlannedExercise, Session
from fitpilot.tools import exercises as exlib

CONDITIONING_MINUTES_PER_SET = 12


def epley_1rm(weight_kg: float, reps: int) -> float:
    """Estimated one-rep max (Epley 1985): weight x (1 + reps / 30). 1 rep returns the weight."""
    if reps <= 0 or weight_kg <= 0:
        raise ValueError("weight and reps must be positive")
    if reps == 1:
        return round(weight_kg, 1)
    return round(weight_kg * (1 + reps / 30), 1)


def rest_for(ex: PlannedExercise) -> int:
    return ex.rest_seconds or settings()["training"]["rest_seconds"][ex.role]


def exercise_minutes(ex: PlannedExercise) -> float:
    info = exlib.get(ex.exercise_id)
    if info and info["pattern"] == "conditioning":
        return CONDITIONING_MINUTES_PER_SET * ex.sets
    per_set = settings()["training"]["seconds_per_set"] + rest_for(ex)
    return ex.sets * per_set / 60


def session_minutes(exercises: list[PlannedExercise]) -> float:
    """Warm-up + sum over exercises of sets x (work time + rest)."""
    total = settings()["training"]["warmup_minutes"] + sum(exercise_minutes(e) for e in exercises)
    return round(total, 1)


def weekly_sets_per_muscle(sessions: list[Session]) -> dict[str, float]:
    """Hard sets per muscle per week: primary muscles count 1 per set, secondary 0.5."""
    totals: dict[str, float] = {}
    for s in sessions:
        for e in s.exercises:
            info = exlib.get(e.exercise_id)
            if not info or info["pattern"] == "conditioning":
                continue
            for m in info["primary"]:
                totals[m] = totals.get(m, 0) + e.sets
            for m in info["secondary"]:
                totals[m] = totals.get(m, 0) + 0.5 * e.sets
    return {m: round(v, 1) for m, v in sorted(totals.items())}


# ---------------------------------------------------------------- LLM-facing tool
class CalcExercise(BaseModel):
    exercise_id: str
    sets: int
    role: Literal["main", "accessory"] = "accessory"
    rest_seconds: int = 0


class CalcSession(BaseModel):
    name: str
    exercises: list[CalcExercise]


class TrainingCalcArgs(BaseModel):
    op: Literal["session_minutes", "weekly_volume", "e1rm"]
    sessions: list[CalcSession] = Field(default_factory=list,
                                        description="For session_minutes / weekly_volume")
    weight_kg: float | None = Field(None, description="For e1rm")
    reps: int | None = Field(None, description="For e1rm")


def training_calculator(op: str, sessions: list | None = None, weight_kg: float | None = None,
                        reps: int | None = None) -> dict:
    if fault_injected("training_calculator"):
        return {"ok": False, "error": "calculator unavailable (injected fault)"}
    try:
        if op == "e1rm":
            return {"ok": True, "error": None, "e1rm_kg": epley_1rm(weight_kg, reps),
                    "formula": "Epley: w x (1 + reps/30)"}
        parsed = [s if isinstance(s, CalcSession) else CalcSession.model_validate(s) for s in sessions or []]
        real = [Session(name=s.name, day="mon",
                        exercises=[PlannedExercise(exercise_id=e.exercise_id, sets=e.sets, role=e.role,
                                                   rest_seconds=e.rest_seconds) for e in s.exercises])
                for s in parsed]
        if op == "session_minutes":
            return {"ok": True, "error": None,
                    "minutes": {s.name: session_minutes(s.exercises) for s in real},
                    "formula": "warm-up + sets x (40 s work + rest)"}
        if op == "weekly_volume":
            return {"ok": True, "error": None, "weekly_sets_per_muscle": weekly_sets_per_muscle(real)}
        return {"ok": False, "error": f"unknown op {op}"}
    except Exception as exc:  # tools never raise
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


def make_training_calculator_tool() -> StructuredTool:
    return StructuredTool.from_function(
        training_calculator, name="training_calculator", args_schema=TrainingCalcArgs,
        description="Compute session minutes, weekly sets per muscle, or an estimated 1-rep max.")
