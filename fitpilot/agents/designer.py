"""Program Designer agent.

The LLM chooses the split, exercises (only from exercise_search results), sets/reps/RIR and
days, using tools as it sees fit. Code then normalises the draft and expands it into a
4-week block with progression and a deload (DECISIONS D05). If the LLM is unavailable a
deterministic fallback builds a plan from the playbook so the run never dead-ends.
"""
from __future__ import annotations

import itertools
import json
import math

from fitpilot.agents.base import mark_read, new_msg, run_tool_loop, system_prompt, trace_message, unread
from fitpilot.core.config import demo_flaw, playbook, settings
from fitpilot.core.llm import LLMError, get_llm
from fitpilot.core.state import (ChatMsg, PROGRAM_DECISIONS, WEEKDAYS, FitState, PlannedExercise, ProgramDraft, Session,
                                 TrainingBlock, UserProfile, WeekPlan)
from fitpilot.core.trace import Tracer, short
from fitpilot.planning import tasks as tg
from fitpilot.tools import calculators as calc
from fitpilot.tools import exercises as exlib
from fitpilot.tools import knowledge as kb


# ---------------------------------------------------------------- playbook helpers
def candidate_splits(p: UserProfile) -> list[dict]:
    days = min(p.days_per_week or 3, len(p.available_days or WEEKDAYS))
    splits = [s for s in playbook()["splits"] if s["days"] == days]
    if not splits:  # fall back to the largest split that fits
        fitting = [s for s in playbook()["splits"] if s["days"] <= days]
        splits = [max(fitting, key=lambda s: s["days"])] if fitting else [playbook()["splits"][0]]
    good = [s for s in splits if "goals" not in s or p.goal in s["goals"]]
    return good or splits


def ranges(p: UserProfile) -> dict:
    g = playbook()["goals"][p.goal or "general_fitness"]
    return {"main_reps": g["main_reps"], "accessory_reps": g["acc_reps"],
            "rir": playbook()["rir"][p.experience or "beginner"], "sets": playbook()["sets"]}


def spread_days(available: list[str], n: int) -> list[str]:
    """Choose n training days from the available ones, maximising rest between sessions."""
    avail = sorted(set(available), key=WEEKDAYS.index)
    if n >= len(avail):
        return avail

    def score(combo):
        idx = [WEEKDAYS.index(d) for d in combo]
        gaps = [(idx[(i + 1) % len(idx)] - idx[i]) % 7 or 7 for i in range(len(idx))]
        return (sum(1 for g in gaps if g == 1), -min(gaps))

    return list(min(itertools.combinations(avail, n), key=score))


# ---------------------------------------------------------------- code: normalise + expand
def _clamp(v: int, lo: int, hi: int) -> int:
    return max(lo, min(hi, v))


def normalise(draft: ProgramDraft, p: UserProfile) -> tuple[list[Session], list[str]]:
    r = ranges(p)
    notes = []
    sessions = []
    for s in draft.sessions:
        exs = []
        for e in s.exercises:
            reps = r["main_reps"] if e.role == "main" else r["accessory_reps"]
            lo, hi = _clamp(e.rep_low, *reps), _clamp(e.rep_high, *reps)
            rir = _clamp(e.rir, *r["rir"])
            if (lo, hi, rir) != (e.rep_low, e.rep_high, e.rir):
                notes.append(f"{e.exercise_id}: reps/RIR clamped to playbook range")
            exs.append(e.model_copy(update={"rep_low": min(lo, hi), "rep_high": max(lo, hi), "rir": rir}))
        sessions.append(Session(name=s.name, day=s.day, exercises=exs, est_minutes=calc.session_minutes(exs)))
    return sessions, notes


def expand_weeks(sessions: list[Session], limit: int | None) -> list[WeekPlan]:
    pb = playbook()["progression"]

    def week(sess_fn, n, focus):
        out = []
        for s in sessions:
            exs = [sess_fn(e) for e in s.exercises]
            out.append(Session(name=s.name, day=s.day, exercises=exs, est_minutes=calc.session_minutes(exs)))
        return WeekPlan(week=n, focus=focus, sessions=out)

    w1 = week(lambda e: e, 1, "Base week: learn the movements, stay at the target RIR")
    w2 = week(lambda e: e.model_copy(update={"rir": max(e.rir - 1, 1)}), 2, pb["week2"])
    # week 3: +1 set on main lifts, but only while the session still fits the time limit
    w3_sessions = []
    for s in w2.sessions:
        exs = list(s.exercises)
        for i, e in enumerate(exs):
            if e.role == "main" and e.sets < 5:
                trial = exs[:i] + [e.model_copy(update={"sets": e.sets + 1})] + exs[i + 1:]
                if limit is None or calc.session_minutes(trial) <= limit:
                    exs = trial
        w3_sessions.append(Session(name=s.name, day=s.day, exercises=exs, est_minutes=calc.session_minutes(exs)))
    w3 = WeekPlan(week=3, focus=pb["week3"], sessions=w3_sessions)
    w4 = week(lambda e: e.model_copy(update={"sets": max(1, math.floor(e.sets * 0.6 + 0.5)),
                                             "rir": min(e.rir + 2, 5)}), 4, pb["week4"])
    return [w1, w2, w3, w4]


# ---------------------------------------------------------------- deterministic fallback
LOADED = {"barbell", "dumbbell", "kettlebell", "machine", "cable"}


def _fallback_rank(ex: dict, main: bool, p: UserProfile) -> tuple:
    """Order search hits for the code designer: a main lift should be loadable (progressive overload needs
    external load), a strength goal favours the barbell, beginners stay on beginner lifts, then lower joint
    risk. Accessories keep the search order (beginner-friendly, fewest joint tags)."""
    loaded = bool(set(ex["equipment"]) & LOADED)
    too_hard = p.experience in (None, "beginner") and ex["level"] != "beginner"
    if not main:
        return (too_hard, len(ex["tags"]), ex["id"])
    return (not loaded, p.goal == "strength" and "barbell" not in ex["equipment"], too_hard, len(ex["tags"]),
            ex["id"])


def fallback_draft(p: UserProfile) -> ProgramDraft:
    """Code-only designer: first safe search hit per slot, trimmed to the time limit."""
    split = candidate_splits(p)[0]
    r = ranges(p)
    equipment, exclude = exlib.available_equipment(p), exlib.excluded_tags(p)
    days = spread_days(p.available_days or WEEKDAYS, len(split["sessions"]))
    sessions = []
    for tmpl, day in zip(split["sessions"], days):
        used: set[str] = set()
        exs = []
        for slot in tmpl["slots"]:
            role_key, pattern = slot.split(":")
            res = exlib.search(pattern=pattern, equipment=equipment, exclude_tags=exclude, k=50)
            hits = sorted(res.get("results", []), key=lambda x: _fallback_rank(x, role_key == "main", p))
            pick = next((x for x in hits if x["id"] not in used), None)
            if pick is None:
                continue
            used.add(pick["id"])
            role = "main" if role_key == "main" else "accessory"
            reps = r["main_reps"] if role == "main" else r["accessory_reps"]
            sets = 1 if pattern == "conditioning" else (3 if role == "main" else 2)
            exs.append(PlannedExercise(exercise_id=pick["id"], role=role, sets=sets, rep_low=reps[0],
                                       rep_high=reps[1], rir=r["rir"][1]))
        while p.session_minutes and calc.session_minutes(exs) > p.session_minutes:
            acc = [i for i, e in enumerate(exs) if e.role == "accessory"]
            if acc:
                exs.pop(acc[-1])
            elif any(e.sets > 2 for e in exs):
                i = max(range(len(exs)), key=lambda k: exs[k].sets)
                exs[i] = exs[i].model_copy(update={"sets": exs[i].sets - 1})
            else:
                break
        sessions.append(Session(name=tmpl["name"], day=day, exercises=exs))
    sessions = spare_back_to_back(sessions, p)
    sessions = trim_volume(sessions, p)
    return ProgramDraft(split_id=split["id"], rationale=f"Playbook default for {split['days']} days per week.",
                        sessions=sessions)


def _hard(s: Session) -> set[str]:
    return {m for e in s.exercises if e.role == "main" for m in (exlib.get(e.exercise_id) or {}).get("primary", [])
            if (exlib.get(e.exercise_id) or {}).get("pattern") != "conditioning"}


def spare_back_to_back(sessions: list[Session], p: UserProfile) -> list[Session]:
    """Rule R6 for the code designer: on consecutive days no muscle is trained hard twice. The later session's
    main lift is swapped for one of the same pattern that spares those muscles, or demoted to an accessory."""
    sessions = [s.model_copy(deep=True) for s in sessions]
    by_day = {WEEKDAYS.index(s.day): s for s in sessions}
    equipment, exclude = exlib.available_equipment(p), exlib.excluded_tags(p)
    acc = ranges(p)["accessory_reps"]
    for idx in sorted(by_day):
        nxt = by_day.get(idx + 1) or (by_day.get(0) if idx == 6 else None)
        if nxt is None or nxt is by_day[idx]:
            continue
        overlap = _hard(by_day[idx]) & _hard(nxt)
        for i, e in enumerate(nxt.exercises):
            info = exlib.get(e.exercise_id) or {}
            if e.role != "main" or not overlap & set(info.get("primary", [])):
                continue
            used = {x.exercise_id for x in nxt.exercises}
            alts = [x for x in exlib.search(pattern=info["pattern"], equipment=equipment, exclude_tags=exclude,
                                            k=50).get("results", [])
                    if x["id"] not in used and not overlap & set(x["primary"])]
            alts.sort(key=lambda x: _fallback_rank(x, True, p))
            if alts:
                nxt.exercises[i] = e.model_copy(update={"exercise_id": alts[0]["id"]})
            else:
                nxt.exercises[i] = e.model_copy(update={"role": "accessory", "rep_low": acc[0], "rep_high": acc[1]})
            overlap = _hard(by_day[idx]) & _hard(nxt)
    return sessions


def trim_volume(sessions: list[Session], p: UserProfile) -> list[Session]:
    """Remove sets until no muscle exceeds the weekly cap in the peak week (rule R7)."""
    cap = settings()["training"]["weekly_sets_cap"][p.experience or "beginner"]
    sessions = [s.model_copy(deep=True) for s in sessions]
    for _ in range(60):
        peak: dict[str, float] = {}
        for w in expand_weeks(sessions, p.session_minutes):
            for m, v in calc.weekly_sets_per_muscle(w.sessions).items():
                peak[m] = max(peak.get(m, 0), v)
        over = [m for m, v in peak.items() if v > cap]
        if not over:
            return sessions
        # the exercise contributing most to an over-cap muscle: accessories first, then most sets
        candidates = [(s_i, e_i, e) for s_i, s in enumerate(sessions) for e_i, e in enumerate(s.exercises)
                      if set((exlib.get(e.exercise_id) or {}).get("primary", [])) & set(over)]
        s_i, e_i, e = max(candidates, key=lambda c: (c[2].role == "accessory", c[2].sets))
        if e.sets > 1:
            sessions[s_i].exercises[e_i] = e.model_copy(update={"sets": e.sets - 1})
        else:
            sessions[s_i].exercises.pop(e_i)
    return sessions


# ---------------------------------------------------------------- agent node
def _context(p: UserProfile, feedback: list, current: TrainingBlock | None) -> str:
    splits = candidate_splits(p)
    split_text = "\n".join(f"- {s['id']}: " + "; ".join(f"{x['name']} = {x['slots']}" for x in s["sessions"])
                           for s in splits)
    parts = [
        f"User profile: {p.model_dump_json(exclude_none=True)}",
        f"Time limit per session: {p.session_minutes} min (includes {settings()['training']['warmup_minutes']} min warm-up)",
        f"Available days: {p.available_days}; suggested spread: {spread_days(p.available_days or WEEKDAYS, len(splits[0]['sessions']))}",
        f"Joint tags excluded automatically: {exlib.excluded_tags(p) or 'none'}",
        f"Candidate splits (slot = role:pattern):\n{split_text}",
        f"Allowed ranges: {json.dumps(ranges(p))}",
        f"Weekly volume cap: at most {settings()['training']['weekly_sets_cap'][p.experience or 'beginner']} sets per "
        "muscle per week (primary muscle = 1 per set, secondary = 0.5). Week 3 adds 1 set to each main lift if time "
        "allows, so keep week-1 volume about 3 sets per muscle below the cap.",
        "Design week 1 only: code adds the week-3 overload and the week-4 deload.",
        f"Decisions you must support with citations: {', '.join(PROGRAM_DECISIONS)}.",
    ]
    if current is not None:
        cur = [{"name": s.name, "day": s.day, "exercises": [e.model_dump(include={"exercise_id", "role", "sets",
                                                                                    "rep_low", "rep_high", "rir"})
                                                              for e in s.exercises]} for s in current.sessions]
        parts.append(f"CURRENT PLAN (version {current.version}) to revise:\n{json.dumps(cur)}")
    for m in feedback:
        if m.kind == "revise_request":
            parts.append(f"SAFETY REVIEWER revise request: {m.text}\nViolations: "
                         f"{json.dumps((m.payload or {}).get('violations', []))}\n"
                         f"Guidance: {json.dumps((m.payload or {}).get('guidance', []))}")
        else:
            parts.append(f"USER FEEDBACK to apply: {m.text}")
    return "\n\n".join(parts)


def designer_node(state: FitState) -> dict:
    T = Tracer("program_designer")
    tasks = list(state["tasks"])
    task = tg.get(tasks, state.get("current_task"))
    if task.type == "adapt_program":
        return adapt_program(state, T, tasks, task)
    if task.type == "revise_program" and _is_adapted(state) and \
            not unread(state, "program_designer", {"user_feedback"}):
        return repair_program(state, T, tasks, task)
    p: UserProfile = state["profile"]
    history = list(state.get("program_history") or [])
    feedback = unread(state, "program_designer", {"revise_request", "user_feedback"})
    inbox = mark_read(list(state.get("inbox") or []), {m.id for m in feedback})
    for m in feedback:
        T("info", f"reading {m.kind} from {m.sender}: {short(m.text, 120)}")
    revising = task.type == "revise_program"
    current = state.get("program") if revising else None

    kb_log: list[dict] = []
    tools = [exlib.make_exercise_search_tool(p), calc.make_training_calculator_tool(),
             kb.make_retrieve_knowledge_tool(kb_log)]
    degraded = False
    try:
        draft = run_tool_loop(get_llm(), "program_designer", system_prompt("program_designer"),
                              _context(p, feedback, current), tools, ProgramDraft, T)
        T("llm", f"draft: split={draft.split_id}, {len(draft.sessions)} sessions; {short(draft.rationale, 140)}")
    except LLMError as exc:
        T("error", f"designer LLM failed ({short(str(exc), 100)}); using the code fallback designer", {"error": str(exc)[:800]})
        draft, degraded = fallback_draft(p), True
        draft.citations = kb.fallback_citations(PROGRAM_DECISIONS, kb_log)
        T("info", f"fallback cited {len(draft.citations)} source(s) from its own retrieval")

    sessions, notes = normalise(draft, p)
    for n in notes:
        T("validator", n)
    version = len(history) + 1
    if demo_flaw("overlong_session") and version == 1:
        sessions = [s.model_copy(update={"exercises": exs, "est_minutes": calc.session_minutes(exs)})
                    for s in sessions
                    for exs in [[e.model_copy(update={"sets": e.sets + 2}) for e in s.exercises]]]
        T("info", "DEMO FLAW: +2 sets on every exercise of draft v1 (to show the review loop)")
    block = TrainingBlock(version=version, split_id=draft.split_id, rationale=draft.rationale, sessions=sessions,
                          weeks=expand_weeks(sessions, p.session_minutes), changes_made=draft.changes_made,
                          citations=draft.citations, retrieved_ids=kb.retrieved_ids(kb_log),
                          retrieval_error=kb.retrieval_error(kb_log), degraded=degraded)
    if current is not None and current.current_week > 1:
        # mid-block rebuild (the user asked for a different plan): weeks already lived stay as they were
        past = [w.model_copy(deep=True) for w in current.weeks if w.week < current.current_week]
        block.weeks = past + [w for w in block.weeks if w.week >= current.current_week]
        block.current_week, block.days_done = current.current_week, current.days_done
        block.reason = "rebuilt at the user's request"
        approved_v = state.get("approved_version")
        if approved_v:
            from fitpilot.progress import adapt
            block.diff = adapt.diff_blocks(history[approved_v - 1], block)
    if block.retrieval_error:
        T("error", f"no sources for v{version}: {block.retrieval_error}; the plan follows the coded playbook only")
    T("info", f"retrieved {len(block.retrieved_ids)} source(s); cited "
              f"{sorted({c.source_id for c in block.citations})}")
    mins = {s.name: s.est_minutes for s in sessions}
    T("decision", f"program v{version} built ({'fallback' if degraded else 'LLM'}): minutes={mins}",
      {"weekly_sets": calc.weekly_sets_per_muscle(block.weeks[2].sessions)})
    if block.changes_made:
        T("info", f"changes: {block.changes_made}")
    # collaboration: the Nutrition Coach sizes energy needs from the actual training load
    if any(t.owner == "nutrition" and t.status == "pending" for t in tasks):
        load = {"training_days": len(sessions),
                "avg_session_minutes": round(sum(s.est_minutes or 0 for s in sessions) / max(len(sessions), 1)),
                "weekly_sets_peak": round(sum(calc.weekly_sets_per_muscle(block.weeks[2].sessions).values()))}
        msg = new_msg("program_designer", "nutrition", "training_load",
                      f"Program v{version}: {load['training_days']} sessions/week, about "
                      f"{load['avg_session_minutes']} min each", load)
        trace_message(T, msg)
        inbox = inbox + [msg]
    return {"program": block, "program_history": history + [block], "inbox": inbox,
            "tasks": tg.set_status(tasks, task.id, "done", f"program v{version}"), "trace": T.events}


# ---------------------------------------------------------------- mid-block adaptation (M3)
def adapt_program(state: FitState, T: Tracer, tasks, task) -> dict:
    """Apply adaptation proposals and events to the coming weeks with code (DECISIONS D38)."""
    from fitpilot.core import clock
    from fitpilot.core.state import WEEKDAYS
    from fitpilot.progress import adapt

    p: UserProfile = state["profile"]
    msgs = unread(state, "program_designer", {"adaptation_proposal", "event"})
    inbox = mark_read(list(state.get("inbox") or []), {m.id for m in msgs})
    base: TrainingBlock = state["program"]
    history = list(state.get("program_history") or [])
    today = clock.today()
    week_now = clock.week_of(state.get("plan_start"), today)
    new = adapt.new_version(base, len(history) + 1, "", week_now, WEEKDAYS.index(clock.weekday_code(today)))
    notes, reasons, citations, retrieved = [], [], list(base.citations), set(base.retrieved_ids)
    for m in msgs:
        pl = m.payload or {}
        T("info", f"reading {m.kind} from {m.sender}: {short(m.text, 120)}")
        if m.kind == "event" and pl.get("type") == "missed_session":
            notes.append(adapt.move_session(new, pl["week"], pl["session"], pl["day"], pl.get("offer_days", []), p))
            reasons.append("missed session")
        elif m.kind == "event" and pl.get("type") == "travel":
            notes.append(adapt.travel_week(new, pl["week"], pl["equipment"], p))
            reasons.append(f"travel in week {pl['week']}")
        elif m.kind == "adaptation_proposal" and pl.get("op") == "fill_slots":
            notes.append(adapt.fill_slots(new, pl["slots"], p))
            reasons.append("replace exercises removed after a pain report (R10)")
        elif m.kind == "adaptation_proposal":
            frm = pl.get("apply_from_week", week_now + 1)
            retrieved |= set(pl.get("retrieved_ids", []))
            for a in pl.get("adaptations", []):
                kind, target = a["type"], a.get("target")
                if kind == "change_rep_scheme":
                    notes.append(adapt.change_rep_scheme(new, frm, target, p))
                elif kind == "swap_variation":
                    notes.append(adapt.swap_variation(new, frm, target, p))
                elif kind == "reduce_volume":
                    notes.append(adapt.reduce_volume(new, frm))
                elif kind == "deload_forward":
                    notes.append(adapt.deload_forward(new, frm))
                elif kind == "shorten_sessions":
                    notes.append(adapt.shorten_sessions(new, frm))
                elif kind == "drop_session":
                    notes.append(adapt.drop_session(new, frm))
                if a.get("citation"):
                    citations.append(a["citation"])
                reasons.append(f"{a['signal']} -> {kind}")
    cap = settings()["training"]["weekly_sets_cap"][p.experience or "beginner"]
    vol = adapt.cap_volume(new, cap)
    if vol.startswith("trimmed"):
        notes.append(vol)
    for n in notes:
        T("tool", f"adapt (code): {n}")
    new.diff = adapt.diff_blocks(base, new)
    new.changes_made, new.reason = notes, "; ".join(dict.fromkeys(reasons)) or "adaptation"
    from fitpilot.core.state import Citation
    new.citations = [c if isinstance(c, Citation) else Citation(**c) for c in citations]
    new.retrieved_ids = sorted(retrieved)
    if not new.diff:
        T("decision", "no change to the coming weeks; keeping the current version")
        why = "; ".join(n for n in notes if "no change" in n or "not a coming week" in n) or "nothing to change"
        return {"inbox": inbox, "trace": T.events,
                "chat": [ChatMsg(role="assistant", agent="program_designer",
                                 text=f"Your program stays as it is ({why}).")],
                "tasks": tg.set_status(tasks, task.id, "done", "no change needed")}
    T("decision", f"program v{new.version} ({new.reason}): {len(new.diff)} change(s)", {"diff": new.diff})
    return {"program": new, "program_history": history + [new], "inbox": inbox, "trace": T.events,
            "tasks": tg.set_status(tasks, task.id, "done", f"program v{new.version}")}


def _is_adapted(state: FitState) -> bool:
    program = state.get("program")
    return program is not None and bool(program.reason) and state.get("approved_version") is not None


def repair_program(state: FitState, T: Tracer, tasks, task) -> dict:
    """The reviewer rejected an adapted version: fix it with code instead of rebuilding the whole block."""
    from fitpilot.progress import adapt
    from fitpilot.safety import rules

    p: UserProfile = state["profile"]
    feedback = unread(state, "program_designer", {"revise_request"})
    inbox = mark_read(list(state.get("inbox") or []), {m.id for m in feedback})
    for m in feedback:
        T("info", f"reading {m.kind} from {m.sender}: {short(m.text, 120)}")
    base: TrainingBlock = state["program"]
    history = list(state.get("program_history") or [])
    approved = history[state["approved_version"] - 1]
    new = adapt.new_version(base, len(history) + 1, base.reason, base.current_week, base.days_done)
    notes = [adapt.cap_volume(new, settings()["training"]["weekly_sets_cap"][p.experience or "beginner"])]
    for _ in range(3):
        if not rules.r5_time_fit(new, p):
            break
        notes.append(adapt.shorten_sessions(new, new.current_week))
    for n in notes:
        T("tool", f"repair (code): {n}")
    new.changes_made = list(base.changes_made) + notes
    new.diff = adapt.diff_blocks(approved, new)
    T("decision", f"program v{new.version}: v{base.version} repaired in code ({new.reason})", {"diff": new.diff})
    return {"program": new, "program_history": history + [new], "inbox": inbox, "trace": T.events,
            "tasks": tg.set_status(tasks, task.id, "done", f"program v{new.version} (repaired)")}
