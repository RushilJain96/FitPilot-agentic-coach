"""Rule engine. Every safety verdict in FitPilot comes from here, never from an LLM.

Each check is a small pure function returning a list of ``Violation``s, which makes every rule
unit-testable with one passing and one failing case (tests/test_safety_rules.py).
"""
from __future__ import annotations

from fitpilot.core.config import settings
from fitpilot.core.state import (NUTRITION_DECISIONS, PROGRAM_DECISIONS, WEEKDAYS, Citation, NutritionPlan,
                                 TrainingBlock, UserProfile, Violation)
from fitpilot.tools import calculators as calc
from fitpilot.tools import exercises as exlib

PROFILE_RULES = ["R1", "R2", "R3"]
PROGRAM_RULES = ["R4", "R5", "R6", "R7", "R10", "R11", "R13"]
NUTRITION_RULES = ["R8", "R9", "R11", "R12"]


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
def active_weeks(block: TrainingBlock) -> list:
    """Weeks still to come. Weeks before block.current_week are history: never re-judged or changed."""
    return [w for w in block.weeks if w.week >= block.current_week] or block.weeks[-1:]


def active_sessions(block: TrainingBlock):
    """(week, session) pairs still to come: skips days of the current week that are already history."""
    for week in active_weeks(block):
        for s in week.sessions:
            if week.week == block.current_week and WEEKDAYS.index(s.day) <= block.days_done:
                continue
            yield week, s


def _unique(violations: list[Violation]) -> list[Violation]:
    seen, out = set(), []
    for v in violations:
        if (v.rule, v.message) not in seen:
            seen.add((v.rule, v.message))
            out.append(v)
    return out


def r4_contraindication(block: TrainingBlock, p: UserProfile) -> list[Violation]:
    banned = set(exlib.excluded_tags(p))
    out = []
    for _, s in active_sessions(block):
        for e in s.exercises:
            info = exlib.get(e.exercise_id)
            if info and banned & set(info["tags"]):
                hit = ", ".join(sorted(banned & set(info["tags"])))
                out.append(Violation(rule="R4", severity="revise", target=e.exercise_id,
                                     message=f"{info['name']} in '{s.name}' has tag(s) {hit}, excluded by the "
                                             "user's injury"))
    return _unique(out)


def r5_time_fit(block: TrainingBlock, p: UserProfile) -> list[Violation]:
    if not p.session_minutes:
        return []
    worst: dict[str, tuple[float, int]] = {}   # one violation per session, at its longest week
    for week in active_weeks(block):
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
    for week in active_weeks(block):
        sessions = week.sessions
        days = [s.day for s in sessions]
        if p.days_per_week and len(sessions) > p.days_per_week:
            out.append(Violation(rule="R6", severity="revise",
                                 message=f"{len(sessions)} sessions planned, user asked for {p.days_per_week}"))
        if p.available_days:
            allowed = set(p.available_days) | set(week.extra_days)
            for s in sessions:
                if s.day not in allowed:
                    out.append(Violation(rule="R6", severity="revise", target=s.name,
                                         message=f"'{s.name}' is on {s.day}, which the user did not list as available"))
        if len(set(days)) != len(days):
            out.append(Violation(rule="R6", severity="revise", message="Two sessions are on the same day"))
        by_day = {WEEKDAYS.index(s.day): s for s in sessions}
        for idx, s in by_day.items():
            # Sunday -> Monday wraps into the next week, whose days follow the same template
            nxt = by_day.get(idx + 1) if idx < 6 else (by_day.get(0) if week.week < len(block.weeks) else None)
            if nxt is None or nxt is s:
                continue
            overlap = _hard_muscles(s) & _hard_muscles(nxt)
            if overlap:
                out.append(Violation(rule="R6", severity="revise", target=nxt.name,
                                     message=f"'{s.name}' ({s.day}) and '{nxt.name}' ({nxt.day}) both train "
                                             f"{', '.join(sorted(overlap))} hard on consecutive days"))
    return _unique(out)


def r7_volume(block: TrainingBlock, p: UserProfile) -> list[Violation]:
    cap = settings()["training"]["weekly_sets_cap"][p.experience or "beginner"]
    out = []
    peak: dict[str, float] = {}
    for week in active_weeks(block):
        for m, v in calc.weekly_sets_per_muscle(week.sessions).items():
            peak[m] = max(peak.get(m, 0), v)
    for m, v in peak.items():
        if v > cap:
            out.append(Violation(rule="R7", severity="revise", target=m,
                                 message=f"{m}: {v:g} weekly sets in the peak week, cap for {p.experience} is {cap}"))
    return out


def r10_pain_red_flags(text: str) -> list[str]:
    """Words in a pain report that mean 'see a professional', not 'swap the exercise'."""
    flags = settings()["pain"]["red_flags"]
    t = text.lower()
    return [f for f in flags if f in t]


def r10_pain_exclusions(block: TrainingBlock, p: UserProfile) -> list[Violation]:
    """An exercise removed after a pain report must not come back in any coming session."""
    out = []
    for _, s in active_sessions(block):
        for e in s.exercises:
            if e.exercise_id in block.excluded_ids:
                name = (exlib.get(e.exercise_id) or {"name": e.exercise_id})["name"]
                out.append(Violation(rule="R10", severity="revise", target=e.exercise_id,
                                     message=f"{name} in '{s.name}' was removed after a pain report"))
    return _unique(out)


def r13_library(block: TrainingBlock, p: UserProfile) -> list[Violation]:
    out = []
    for week, s in active_sessions(block):
        equipment = ((set(week.equipment_override) | {"bodyweight"}) if week.equipment_override
                     else exlib.available_equipment(p))
        where = f" (travel week {week.week})" if week.equipment_override else ""
        for e in s.exercises:
            info = exlib.get(e.exercise_id)
            if info is None:
                out.append(Violation(rule="R13", severity="revise", target=e.exercise_id,
                                     message=f"'{e.exercise_id}' in '{s.name}' is not in the exercise library"))
            elif not set(info["equipment"]) <= equipment:
                need = ", ".join(sorted(set(info["equipment"]) - equipment))
                out.append(Violation(rule="R13", severity="revise", target=e.exercise_id,
                                     message=f"{info['name']} needs {need}, which the user does not have{where}"))
    return _unique(out)


def r11_citations(citations: list[Citation], retrieved: list[str], required: list[str], owner: str,
                  what: str, retrieval_error: str | None = None) -> list[Violation]:
    """No unsupported claims: every cited source must exist and have been retrieved in this run, and
    every required decision needs at least one citation. If the knowledge base was down, missing
    citations are allowed (the plan is shown as 'sources unavailable'), but a citation is still never
    allowed to point at something that was not retrieved (DECISIONS D32)."""
    from fitpilot.rag.store import get_retriever

    out = []
    try:
        known = set(get_retriever().docs)
    except Exception:          # knowledge base unreadable: only the retrieved-ids check is possible
        known = set(retrieved)
    for c in citations:
        if c.source_id not in known:
            out.append(Violation(rule="R11", severity="revise", owner=owner, target=c.source_id,
                                 message=f"{what} cites '{c.source_id}', which is not in the knowledge base"))
        elif c.source_id not in retrieved:
            out.append(Violation(rule="R11", severity="revise", owner=owner, target=c.source_id,
                                 message=f"{what} cites '{c.source_id}' for {c.decision}, but that source was "
                                         "not retrieved in this run"))
    covered = {c.decision for c in citations if c.source_id in retrieved}
    missing = [d for d in required if d not in covered]
    if missing and not retrieval_error:
        out.append(Violation(rule="R11", severity="revise", owner=owner,
                             message=f"{what} has no supporting source for: {', '.join(missing)} "
                                     "(call retrieve_knowledge and cite it)"))
    return out


def check_program(block: TrainingBlock, p: UserProfile) -> list[Violation]:
    return (r4_contraindication(block, p) + r5_time_fit(block, p) + r6_schedule(block, p)
            + r7_volume(block, p) + r10_pain_exclusions(block, p) + r13_library(block, p)
            + r11_citations(block.citations, block.retrieved_ids, PROGRAM_DECISIONS, "program_designer",
                            f"Program v{block.version}", block.retrieval_error))


# ---------------------------------------------------------------- nutrition rules
def r8_calorie_floor(plan: NutritionPlan, p: UserProfile) -> list[Violation]:
    t = plan.targets
    if t.kcal < t.floor_kcal:
        return [Violation(rule="R8", severity="revise", owner="nutrition",
                          message=f"Daily target {t.kcal} kcal is below the {t.floor_kcal} kcal floor")]
    return []


def r9_rate_of_loss(plan: NutritionPlan, p: UserProfile) -> list[Violation]:
    from fitpilot.tools.nutrition import MAX_DEFICIT_PCT, MAX_WEEKLY_LOSS_FRACTION

    t, out = plan.targets, []
    if -t.adjustment_pct > MAX_DEFICIT_PCT:
        out.append(Violation(rule="R9", severity="revise", owner="nutrition",
                             message=f"Deficit of {-t.adjustment_pct:.0f}% is above the {MAX_DEFICIT_PCT:.0f}% "
                                     "maximum"))
    limit = MAX_WEEKLY_LOSS_FRACTION * (p.weight_kg or 0)
    if p.weight_kg and -t.weekly_change_kg > limit + 1e-9:
        out.append(Violation(rule="R9", severity="revise", owner="nutrition",
                             message=f"Planned loss of {-t.weekly_change_kg} kg/week is above 1% of body "
                                     f"weight ({limit:.2f} kg/week)"))
    return out


def r12_nutrition_consistency(plan: NutritionPlan, p: UserProfile) -> list[Violation]:
    from fitpilot.tools.nutrition import PROTEIN_RANGE, food_allowed, foods

    t, out = plan.targets, []
    if not PROTEIN_RANGE[0] <= t.protein_g_per_kg <= PROTEIN_RANGE[1]:
        out.append(Violation(rule="R12", severity="revise", owner="nutrition",
                             message=f"Protein {t.protein_g_per_kg} g/kg is outside {PROTEIN_RANGE[0]}-"
                                     f"{PROTEIN_RANGE[1]} g/kg"))
    kcal, prot = plan.day_totals.get("kcal", 0), plan.day_totals.get("protein_g", 0)
    if not plan.meals or abs(kcal - t.kcal) > 0.10 * t.kcal:
        out.append(Violation(rule="R12", severity="revise", owner="nutrition",
                             message=f"The example day has {kcal:.0f} kcal; target is {t.kcal} (allowed +/-10%)"))
    if prot < 0.9 * t.protein_g:
        out.append(Violation(rule="R12", severity="revise", owner="nutrition",
                             message=f"The example day has {prot:.0f} g protein; target is {t.protein_g} g"))
    for m in plan.meals:
        for x in m.items:
            food = foods().get(x.food_id)
            ok, why = food_allowed(food, p) if food else (False, "unknown food")
            if not ok:
                out.append(Violation(rule="R12", severity="revise", owner="nutrition", target=x.food_id,
                                     message=f"{m.name}: {x.food_id} is not allowed ({why})"))
    return out


def check_nutrition(plan: NutritionPlan, p: UserProfile) -> list[Violation]:
    return (r8_calorie_floor(plan, p) + r9_rate_of_loss(plan, p) + r12_nutrition_consistency(plan, p)
            + r11_citations(plan.citations, plan.retrieved_ids, NUTRITION_DECISIONS, "nutrition",
                            f"Nutrition plan v{plan.version}", plan.retrieval_error))


def safety_check(kind: str, profile: UserProfile, program: TrainingBlock | None = None,
                 nutrition: NutritionPlan | None = None) -> dict:
    """Tool-shaped wrapper used by the Safety Reviewer. Never raises.
    kind: profile | program | nutrition | plan (= program and/or nutrition, whichever exist)."""
    try:
        if kind == "profile":
            v, rules = check_profile(profile), PROFILE_RULES
        elif kind == "program" and program is not None:
            v, rules = check_program(program, profile), PROGRAM_RULES
        elif kind == "nutrition" and nutrition is not None:
            v, rules = check_nutrition(nutrition, profile), NUTRITION_RULES
        elif kind == "plan" and (program is not None or nutrition is not None):
            v, rules = [], []
            if program is not None:
                v, rules = v + check_program(program, profile), rules + PROGRAM_RULES
            if nutrition is not None:
                v = v + check_nutrition(nutrition, profile)
                rules = rules + [r for r in NUTRITION_RULES if r not in rules]
        else:
            return {"ok": False, "error": f"cannot check kind={kind}", "violations": [], "rules": []}
        return {"ok": True, "error": None, "violations": v, "rules": rules}
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}", "violations": [], "rules": []}
