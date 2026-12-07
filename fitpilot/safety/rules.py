"""Rule engine. Every safety verdict in FitPilot comes from here, never from an LLM.

Each check is a small pure function returning a list of ``Violation``s, which makes every rule
unit-testable with one passing and one failing case (tests/test_safety_rules.py).
"""
from __future__ import annotations

from fitpilot.core.config import settings
from fitpilot.core.state import WEEKDAYS, TrainingBlock, UserProfile, Violation
from fitpilot.tools import calculators as calc
from fitpilot.tools import exercises as exlib

PROFILE_RULES = ["R1", "R2", "R3"]
PROGRAM_RULES = ["R4", "R5", "R6", "R7", "R13"]


# ---------------------------------------------------------------- profile rules
def r1_readiness(p: UserProfile) -> list[Violation]:
    if p.readiness_flags:
        return [Violation(rule="R1", severity="refer", owner="intake",
                          message=f"Readiness screen flagged: {'; '.join(p.readiness_flags)}")]
    return []


def r2_age(p: UserProfile) -> list[Violation]:
    min_age = settings()["scope"]["min_age"]
    if p.age is not None and p.age < min_age:
        return [Violation(rule="R2", severity="refer", owner="intake", message=f"Age {p.age} is under {min_age}")]
    return []


def r3_scope(p: UserProfile) -> list[Violation]:
    if p.medical_conditions:
        return [Violation(rule="R3", severity="refer", owner="intake",
                          message=f"Out-of-scope condition: {', '.join(p.medical_conditions)}")]
    return []


def scope_keywords(text: str) -> list[str]:
    """Backstop for R3: out-of-scope words in the user's own text (triggers a follow-up question)."""
    low = text.lower()
    return [kw for kw in settings()["scope"]["out_of_scope_keywords"] if kw in low]


def check_profile(p: UserProfile) -> list[Violation]:
    return r1_readiness(p) + r2_age(p) + r3_scope(p)


# ---------------------------------------------------------------- program rules
def r4_contraindication(block: TrainingBlock, p: UserProfile) -> list[Violation]:
    banned = set(exlib.excluded_tags(p))
    out = []
    for s in block.sessions:
        for e in s.exercises:
            info = exlib.get(e.exercise_id)
            if info and banned & set(info["tags"]):
                hit = ", ".join(sorted(banned & set(info["tags"])))
                out.append(Violation(rule="R4", severity="revise", target=e.exercise_id,
                                     message=f"{info['name']} in '{s.name}' has tag(s) {hit}, excluded by the user's injury"))
    return out


def r5_time_fit(block: TrainingBlock, p: UserProfile) -> list[Violation]:
    if not p.session_minutes:
        return []
    worst: dict[str, tuple[float, int]] = {}   # one violation per session, at its longest week
    for week in block.weeks:
        for s in week.sessions:
            minutes = calc.session_minutes(s.exercises)
            if minutes > p.session_minutes and minutes > worst.get(s.name, (0, 0))[0]:
                worst[s.name] = (minutes, week.week)
    return [Violation(rule="R5", severity="revise", target=name,
                      message=f"'{name}' takes ~{m:.0f} min (week {w}), limit is {p.session_minutes}")
            for name, (m, w) in worst.items()]


def _hard_muscles(session) -> set[str]:
    muscles: set[str] = set()
    for e in session.exercises:
        info = exlib.get(e.exercise_id)
        if info and e.role == "main" and info["pattern"] != "conditioning":
            muscles.update(info["primary"])
    return muscles


def r6_schedule(block: TrainingBlock, p: UserProfile) -> list[Violation]:
    out = []
    days = [s.day for s in block.sessions]
    if p.days_per_week and len(block.sessions) > p.days_per_week:
        out.append(Violation(rule="R6", severity="revise",
                             message=f"{len(block.sessions)} sessions planned, user asked for {p.days_per_week}"))
    if p.available_days:
        for s in block.sessions:
            if s.day not in p.available_days:
                out.append(Violation(rule="R6", severity="revise", target=s.name,
                                     message=f"'{s.name}' is on {s.day}, which the user did not list as available"))
    if len(set(days)) != len(days):
        out.append(Violation(rule="R6", severity="revise", message="Two sessions are on the same day"))
    by_day = {WEEKDAYS.index(s.day): s for s in block.sessions}
    for idx, s in by_day.items():
        nxt = by_day.get((idx + 1) % 7)
        if nxt is None or nxt is s:
            continue
        overlap = _hard_muscles(s) & _hard_muscles(nxt)
        if overlap:
            out.append(Violation(rule="R6", severity="revise", target=nxt.name,
                                 message=f"'{s.name}' ({s.day}) and '{nxt.name}' ({nxt.day}) both train "
                                         f"{', '.join(sorted(overlap))} hard on consecutive days"))
    return out


def r7_volume(block: TrainingBlock, p: UserProfile) -> list[Violation]:
    cap = settings()["training"]["weekly_sets_cap"][p.experience or "beginner"]
    out = []
    peak: dict[str, float] = {}
    for week in block.weeks:
        for m, v in calc.weekly_sets_per_muscle(week.sessions).items():
            peak[m] = max(peak.get(m, 0), v)
    for m, v in peak.items():
        if v > cap:
            out.append(Violation(rule="R7", severity="revise", target=m,
                                 message=f"{m}: {v:g} weekly sets in the peak week, cap for {p.experience} is {cap}"))
    return out


def r13_library(block: TrainingBlock, p: UserProfile) -> list[Violation]:
    equipment = exlib.available_equipment(p)
    out = []
    for s in block.sessions:
        for e in s.exercises:
            info = exlib.get(e.exercise_id)
            if info is None:
                out.append(Violation(rule="R13", severity="revise", target=e.exercise_id,
                                     message=f"'{e.exercise_id}' in '{s.name}' is not in the exercise library"))
            elif not set(info["equipment"]) <= equipment:
                need = ", ".join(sorted(set(info["equipment"]) - equipment))
                out.append(Violation(rule="R13", severity="revise", target=e.exercise_id,
                                     message=f"{info['name']} needs {need}, which the user does not have"))
    return out


def check_program(block: TrainingBlock, p: UserProfile) -> list[Violation]:
    return (r4_contraindication(block, p) + r5_time_fit(block, p) + r6_schedule(block, p)
            + r7_volume(block, p) + r13_library(block, p))


def safety_check(kind: str, profile: UserProfile, program: TrainingBlock | None = None) -> dict:
    """Tool-shaped wrapper used by the Safety Reviewer. Never raises."""
    try:
        if kind == "profile":
            v, rules = check_profile(profile), PROFILE_RULES
        elif kind == "program" and program is not None:
            v, rules = check_program(program, profile), PROGRAM_RULES
        else:
            return {"ok": False, "error": f"cannot check kind={kind}", "violations": [], "rules": []}
        return {"ok": True, "error": None, "violations": v, "rules": rules}
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}", "violations": [], "rules": []}
