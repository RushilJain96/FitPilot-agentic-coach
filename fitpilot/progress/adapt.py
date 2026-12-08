"""Block adaptations and version diffs (code; DECISIONS D38).

Each function edits a copy of a TrainingBlock from a given week on and returns a note of what it
did. Weeks before ``current_week`` are history and are never touched. The Designer applies these
after the Progress Analyst (or an event) asks for them, so a mid-block change costs no LLM call
and cannot silently rewrite the rest of the plan. Every new version is then reviewed by the rule
engine and shown to the user with a diff.
"""
from __future__ import annotations

import math

from fitpilot.core.state import WEEKDAYS, Meal, MealItem, NutritionPlan, Session, TrainingBlock, UserProfile
from fitpilot.tools import calculators as calc
from fitpilot.tools import exercises as exlib
from fitpilot.tools import nutrition as nut


def new_version(prev: TrainingBlock, version: int, reason: str, current_week: int,
                days_done: int = -1) -> TrainingBlock:
    """A copy for the next version. Weeks before current_week (and days up to days_done in it) are history."""
    return prev.model_copy(deep=True, update={"version": version, "reason": reason, "current_week": current_week,
                                              "days_done": days_done, "diff": [], "changes_made": [],
                                              "degraded": False})


def _name(eid: str) -> str:
    return (exlib.get(eid) or {"name": eid})["name"]


def _refresh(block: TrainingBlock) -> None:
    for w in block.weeks:
        for s in w.sessions:
            s.est_minutes = calc.session_minutes(s.exercises)


def _weeks(block: TrainingBlock, from_week: int, to_week: int | None = None):
    return [w for w in block.weeks if w.week >= max(from_week, block.current_week)
            and (to_week is None or w.week <= to_week)]


# when no safe exercise of the same pattern exists, try these (same main muscles, different joint demands)
RELATED = {"lunge": ["glute", "knee_extension", "squat"], "squat": ["knee_extension", "glute", "lunge"],
           "hinge": ["glute", "knee_flexion"], "glute": ["hinge"], "horizontal_push": ["vertical_push", "triceps"],
           "vertical_push": ["horizontal_push", "lateral_delt"], "horizontal_pull": ["vertical_pull", "rear_delt"],
           "vertical_pull": ["horizontal_pull"], "knee_extension": ["squat", "lunge"], "knee_flexion": ["hinge"]}


def _alternative(pattern: str, p: UserProfile, avoid: set[str], equipment: set[str] | None = None,
                 primary: list[str] | None = None) -> dict | None:
    for pat in [pattern] + RELATED.get(pattern, []):
        res = exlib.search(pattern=pat, equipment=equipment or exlib.available_equipment(p),
                           exclude_tags=exlib.excluded_tags(p), k=20)
        options = [r for r in res.get("results", []) if r["id"] not in avoid]
        if primary:
            options.sort(key=lambda r: -len(set(r["primary"]) & set(primary)))
            if pat != pattern:          # a related pattern only counts if it trains the same muscles
                options = [r for r in options if set(r["primary"]) & set(primary)]
        if options:
            return options[0]
    return None


# ---------------------------------------------------------------- training adaptations
def change_rep_scheme(block: TrainingBlock, from_week: int, exercise_id: str, p: UserProfile) -> str:
    changed = None
    for w in _weeks(block, from_week):
        for s in w.sessions:
            for i, e in enumerate(s.exercises):
                if e.exercise_id == exercise_id:
                    if e.rep_high - e.rep_low >= 3:
                        lo, hi = e.rep_low, e.rep_low + 2                  # heavier, lower-rep sets
                    else:
                        lo, hi = e.rep_low + 2, e.rep_high + 3             # lighter, higher-rep sets
                    s.exercises[i] = e.model_copy(update={"rep_low": lo, "rep_high": hi})
                    changed = f"{e.rep_low}-{e.rep_high} -> {lo}-{hi} reps"
    return f"{_name(exercise_id)}: rep scheme {changed} from week {from_week}" if changed else \
        f"{_name(exercise_id)} is not in the coming weeks; nothing changed"


def swap_variation(block: TrainingBlock, from_week: int, exercise_id: str, p: UserProfile) -> str:
    info = exlib.get(exercise_id)
    if info is None:
        return f"unknown exercise {exercise_id}"
    in_plan = {e.exercise_id for w in block.weeks for s in w.sessions for e in s.exercises}
    alt = _alternative(info["pattern"], p, in_plan | set(block.excluded_ids) | {exercise_id}, primary=info["primary"])
    if alt is None:
        return f"no safe variation of {info['name']} with the user's equipment; kept it"
    for w in _weeks(block, from_week):
        for s in w.sessions:
            s.exercises = [e.model_copy(update={"exercise_id": alt["id"]}) if e.exercise_id == exercise_id else e
                           for e in s.exercises]
    _refresh(block)
    return f"swapped {info['name']} for {alt['name']} (same pattern: {info['pattern']}) from week {from_week}"


def reduce_volume(block: TrainingBlock, week: int, factor: float = 0.7) -> str:
    for w in _weeks(block, week, week):
        for s in w.sessions:
            s.exercises = [e.model_copy(update={"sets": max(1, round(e.sets * factor))}) for e in s.exercises]
        w.focus = f"Reduced volume (~{factor:.0%} of the sets) after low recovery"
    _refresh(block)
    return f"week {week}: sets cut to about {factor:.0%}"


def deload_forward(block: TrainingBlock, week: int) -> str:
    target = next((w for w in _weeks(block, week, week)), None)
    if target is None:
        return f"week {week} is not a coming week"
    if "Deload" in target.focus:
        return f"week {week} is already a deload; no change"
    before = [s.model_copy(deep=True) for s in target.sessions]   # keeps any swaps already made
    for w in _weeks(block, week):
        if w.week == week:
            w.sessions = [s.model_copy(update={"exercises": [e.model_copy(update={
                "sets": max(1, math.floor(e.sets * 0.6 + 0.5)), "rir": min(e.rir + 2, 5)}) for e in s.exercises]})
                for s in w.sessions]
            w.focus = "Deload brought forward after low recovery: about 60% of the sets, RIR +2"
        elif "Deload" in w.focus:                     # the planned deload becomes a normal week
            w.sessions = [s.model_copy(deep=True) for s in before]
            w.focus = "Normal week (the deload was moved earlier)"
    _refresh(block)
    return f"deload moved to week {week}"


def _done(block: TrainingBlock, week: int, session: Session) -> bool:
    return week == block.current_week and WEEKDAYS.index(session.day) <= block.days_done


def cap_volume(block: TrainingBlock, cap: float) -> str:
    """Keep every coming week under the weekly hard-set cap per muscle (R7) after swaps or fills.

    Takes one set at a time from the exercise that loads the over-cap muscle most, accessories first,
    never below one set, and never from a session that is already done.
    """
    trimmed: list[str] = []
    for w in _weeks(block, block.current_week):
        for _ in range(60):
            over = [m for m, v in calc.weekly_sets_per_muscle(w.sessions).items() if v > cap]
            if not over:
                break
            m = over[0]
            cands = []
            for s in w.sessions:
                if _done(block, w.week, s):
                    continue
                for i, e in enumerate(s.exercises):
                    info = exlib.get(e.exercise_id) or {}
                    weight = 1.0 if m in info.get("primary", []) else 0.5 if m in info.get("secondary", []) else 0
                    if weight and e.sets > 1:
                        cands.append((e.role == "main", -weight, -e.sets, s.name, i, s))
            if not cands:
                break
            *_, i, s = min(cands, key=lambda c: c[:5])
            e = s.exercises[i]
            s.exercises[i] = e.model_copy(update={"sets": e.sets - 1})
            trimmed.append(f"week {w.week} {s.name} {_name(e.exercise_id)}")
    _refresh(block)
    if not trimmed:
        return "volume within the weekly cap"
    return f"trimmed {len(trimmed)} set(s) to stay under {cap:g} weekly sets per muscle (R7)"


def shorten_sessions(block: TrainingBlock, from_week: int) -> str:
    dropped = 0
    for w in _weeks(block, from_week):
        for s in w.sessions:
            acc = [i for i, e in enumerate(s.exercises) if e.role == "accessory"]
            if acc:
                s.exercises.pop(acc[-1])
                dropped += 1
    _refresh(block)
    return f"one accessory removed per session from week {from_week} ({dropped} in total)"


def drop_session(block: TrainingBlock, from_week: int) -> str:
    name = None
    for w in _weeks(block, from_week):
        if len(w.sessions) <= 1:
            continue
        victim = min(w.sessions, key=lambda s: (sum(e.role == "main" for e in s.exercises), -WEEKDAYS.index(s.day)))
        name = victim.name
        w.sessions = [s for s in w.sessions if s is not victim]
    return f"dropped '{name}' from week {from_week}" if name else "no session could be dropped"


def _fits_spacing(sessions: list[Session], moving: Session, day: str) -> bool:
    from fitpilot.safety.rules import _hard_muscles

    idx = WEEKDAYS.index(day)
    for s in sessions:
        if s is moving:
            continue
        j = WEEKDAYS.index(s.day)
        if j == idx or (abs(j - idx) == 1 and _hard_muscles(s) & _hard_muscles(moving)):
            return False
    return True


def move_session(block: TrainingBlock, week: int, session_name: str, today_code: str, offer_days: list[str],
                 p: UserProfile) -> str:
    w = next((x for x in block.weeks if x.week == week), None)
    if w is None:
        return "week not in the block"
    session = next((s for s in w.sessions if s.name == session_name), None)
    if session is None:
        return f"'{session_name}' is not in week {week}"
    after = WEEKDAYS.index(today_code)
    candidates = sorted({d for d in (list(p.available_days or []) + list(offer_days)) if WEEKDAYS.index(d) > after},
                        key=WEEKDAYS.index)
    for day in candidates:
        if _fits_spacing(w.sessions, session, day):
            old = session.day
            session.day = day
            if day not in (p.available_days or []):
                w.extra_days.append(day)
            return f"week {week}: '{session_name}' moved from {old} to {day}"
    w.sessions = [s for s in w.sessions if s is not session]
    return f"week {week}: no free day with enough spacing; '{session_name}' is skipped this week"


def travel_week(block: TrainingBlock, week: int, equipment: list[str], p: UserProfile) -> str:
    w = next((x for x in block.weeks if x.week == week and x.week >= block.current_week), None)
    if w is None:
        return f"week {week} is not a coming week"
    eq = set(equipment) | {"bodyweight"}
    w.equipment_override = sorted(eq)
    swaps, drops = [], []
    for s in w.sessions:
        new = []
        used = {e.exercise_id for e in s.exercises}
        for e in s.exercises:
            info = exlib.get(e.exercise_id) or {}
            if set(info.get("equipment", [])) <= eq:
                new.append(e)
                continue
            alt = _alternative(info.get("pattern", ""), p, used | set(block.excluded_ids), eq, info.get("primary"))
            if alt is None:
                drops.append(info.get("name", e.exercise_id))
                continue
            used.add(alt["id"])
            new.append(e.model_copy(update={"exercise_id": alt["id"]}))
            swaps.append(f"{info.get('name')} -> {alt['name']}")
        s.exercises = new
    w.focus = f"Travel week ({', '.join(sorted(eq))})"
    _refresh(block)
    return f"week {week} travel version: {len(swaps)} swap(s)" + (f", dropped {drops}" if drops else "")


def remove_exercises(block: TrainingBlock, ids: list[str], week: int, after_day: str) -> list[dict]:
    """R10: remove painful exercises from the rest of this week and all coming weeks. Returns the slots."""
    slots = []
    after = WEEKDAYS.index(after_day)
    for w in block.weeks:
        if w.week < week:
            continue
        for s in w.sessions:
            if w.week == week and WEEKDAYS.index(s.day) <= after:
                continue
            keep = []
            for i, e in enumerate(s.exercises):
                if e.exercise_id in ids:
                    slots.append({"week": w.week, "session": s.name, "index": i, "exercise_id": e.exercise_id,
                                  "pattern": (exlib.get(e.exercise_id) or {}).get("pattern"),
                                  "primary": (exlib.get(e.exercise_id) or {}).get("primary", []),
                                  "exercise": e.model_dump()})
                else:
                    keep.append(e)
            s.exercises = keep
    block.excluded_ids = sorted(set(block.excluded_ids) | set(ids))
    _refresh(block)
    return slots


def fill_slots(block: TrainingBlock, slots: list[dict], p: UserProfile) -> str:
    """Designer after R10: put a safe exercise of the same pattern where each removed one was."""
    from fitpilot.core.state import PlannedExercise

    added = {}
    for slot in sorted(slots, key=lambda x: x["index"]):
        w = next((x for x in block.weeks if x.week == slot["week"]), None)
        s = next((x for x in w.sessions if x.name == slot["session"]), None) if w else None
        if s is None:
            continue
        used = {e.exercise_id for e in s.exercises} | set(block.excluded_ids)
        alt = _alternative(slot["pattern"], p, used, None, slot["primary"])
        if alt is None:
            continue
        ex = PlannedExercise(**{**slot["exercise"], "exercise_id": alt["id"]})
        s.exercises.insert(min(slot["index"], len(s.exercises)), ex)
        added[slot["exercise_id"]] = alt["name"]
    _refresh(block)
    if not added:
        return "no safe replacement found; the removed exercises stay out"
    return "; ".join(f"{_name(k)} replaced by {v}" for k, v in added.items())


# ---------------------------------------------------------------- nutrition
def adjust_calories(plan: NutritionPlan, p: UserProfile, delta_kcal: int, version: int) -> NutritionPlan:
    t = plan.targets
    adj = round(t.adjustment_pct + 100 * delta_kcal / t.tdee, 1)
    targets = nut.compute_targets(p, plan.training_days or p.days_per_week or 3, adj, t.protein_g_per_kg)
    meals = [Meal(name=m.name, items=[MealItem(food_id=x.food_id, grams=x.grams) for x in m.items]) for m in plan.meals]
    built, totals, _ = nut.build_meals(meals, targets, p)
    return plan.model_copy(deep=True, update={
        "version": version, "targets": targets, "meals": built, "day_totals": totals,
        "grocery_list": nut.grocery_list(built), "reason": f"calorie adjustment {delta_kcal:+} kcal",
        "diff": [f"energy target {t.kcal} -> {targets.kcal} kcal/day ({delta_kcal:+}); planned change "
                 f"{t.weekly_change_kg:+} -> {targets.weekly_change_kg:+} kg/week"], "changes_made": []})


# ---------------------------------------------------------------- diffs
def diff_blocks(old: TrainingBlock, new: TrainingBlock) -> list[str]:
    """Human-readable changes from `old` to `new` in the coming weeks, grouped across weeks."""
    changes: dict[str, list[int]] = {}

    def add(text: str, week: int) -> None:
        changes.setdefault(text, []).append(week)

    for nw in [w for w in new.weeks if w.week >= new.current_week]:
        ow = next((w for w in old.weeks if w.week == nw.week), None)
        if ow is None:
            continue
        if nw.equipment_override != ow.equipment_override and nw.equipment_override:
            swapped = sum(len({e.exercise_id for e in s.exercises} - {e.exercise_id for e in o.exercises})
                          for s in nw.sessions for o in ow.sessions if o.name == s.name)
            add(f"travel version for {', '.join(nw.equipment_override)}: {swapped} exercise(s) swapped "
                f"for ones that need only that equipment", nw.week)
            for s in nw.sessions:
                o = next((x for x in ow.sessions if x.name == s.name), None)
                if o is not None and o.day != s.day:
                    add(f"'{s.name}' moved {o.day} -> {s.day}", nw.week)
            continue
        week_reshaped = nw.focus != ow.focus and any(k in nw.focus + ow.focus for k in ("Deload", "Reduced", "Normal"))
        if week_reshaped:      # one line for the week instead of one per exercise
            add(f"{ow.focus.split(':')[0]} -> {nw.focus}", nw.week)
        old_s = {s.name: s for s in ow.sessions}
        new_s = {s.name: s for s in nw.sessions}
        for name in old_s.keys() - new_s.keys():
            add(f"'{name}' removed", nw.week)
        for name, s in new_s.items():
            o = old_s.get(name)
            if o is None:
                add(f"'{name}' added on {s.day}", nw.week)
                continue
            if o.day != s.day:
                add(f"'{name}' moved {o.day} -> {s.day}", nw.week)
            o_ex = {e.exercise_id: e for e in o.exercises}
            n_ex = {e.exercise_id: e for e in s.exercises}
            for eid in o_ex.keys() - n_ex.keys():
                add(f"{name}: removed {_name(eid)}", nw.week)
            for eid in n_ex.keys() - o_ex.keys():
                e = n_ex[eid]
                add(f"{name}: added {_name(eid)} {e.sets}x{e.rep_low}-{e.rep_high}", nw.week)
            for eid in n_ex.keys() & o_ex.keys():
                a, b = o_ex[eid], n_ex[eid]
                if not week_reshaped and (a.sets, a.rep_low, a.rep_high, a.rir) != (b.sets, b.rep_low, b.rep_high, b.rir):
                    add(f"{name}: {_name(eid)} {a.sets}x{a.rep_low}-{a.rep_high} RIR {a.rir} -> "
                        f"{b.sets}x{b.rep_low}-{b.rep_high} RIR {b.rir}", nw.week)
    out = []
    for text, weeks in changes.items():
        label = f"Week {weeks[0]}" if len(weeks) == 1 else f"Weeks {weeks[0]}-{weeks[-1]}"
        out.append(f"{label}: {text}")
    return out
