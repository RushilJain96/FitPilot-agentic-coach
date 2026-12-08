"""Safety Reviewer agent.

The verdict comes from the rule engine (code). The LLM only turns violations into a readable
explanation and concrete guidance for the agent that must revise. The reviewer then changes
the task graph itself: it adds a revise task (the validator adds the new review and moves the
approval behind it), or escalates to the Planner after max_revisions.
"""
from __future__ import annotations

from fitpilot.agents.base import mark_read, new_msg, structured_call, system_prompt, trace_message, unread
from fitpilot.core.config import safety_rules, settings
from fitpilot.core.llm import LLMError, get_llm
from fitpilot.core.state import (ChatMsg, FitState, PlanPatch, ReviewExplanation, SafetyReview, TaskProposal,
                                 Violation)
from fitpilot.core.trace import Tracer, short
from fitpilot.planning import tasks as tg
from fitpilot.safety import rules


def _explain(violations: list[Violation], T: Tracer) -> ReviewExplanation:
    listing = "\n".join(f"- {v.rule}: {v.message}" for v in violations)
    try:
        exp = structured_call(get_llm(), "safety_reviewer", system_prompt("safety_reviewer"),
                              f"Violations found by the rule engine:\n{listing}", ReviewExplanation)
        T("llm", f"explanation: {short(exp.summary, 160)}")
        return exp
    except LLMError as exc:
        T("error", f"explanation LLM failed ({short(str(exc), 80)}); using the rule messages")
        return ReviewExplanation(summary="The plan breaks: " + "; ".join(f"{v.rule} {v.message}" for v in violations),
                                 guidance=[v.message for v in violations])


def screen(state: FitState, T: Tracer, tasks, task) -> dict:
    result = rules.safety_check("profile", state["profile"])
    T("tool", f"safety_check(kind=profile) -> {len(result['violations'])} violation(s)",
      {"tool": "safety_check", "rules": result["rules"]})
    refer = [v for v in result["violations"] if v.severity == "refer"]
    if refer:
        for v in refer:
            T("decision", f"{v.rule} REFER: {v.message}")
        for t in tasks:
            if t.status in {"pending", "waiting_human"}:
                tasks = tg.set_status(tasks, t.id, "cancelled", "user referred to a professional")
        tasks = tg.set_status(tasks, task.id, "done", "referred")
        review = SafetyReview(verdict="refer", violations=refer, checked_rules=result["rules"],
                              explanation=safety_rules()["referral_message"].strip())
        return {"tasks": tasks, "review": review, "status": "referred",
                "chat": [ChatMsg(role="assistant", agent="safety_reviewer", text=review.explanation)],
                "trace": T.events}
    T("decision", "readiness and scope checks passed (R1-R3)")
    return {"tasks": tg.set_status(tasks, task.id, "done", "passed R1-R3"), "trace": T.events}


REVISE_TASK = {"program_designer": "revise_program", "nutrition": "revise_nutrition"}


def _artefacts(program, nutrition) -> str:
    parts = []
    if program is not None:
        parts.append(f"program v{program.version}")
    if nutrition is not None:
        parts.append(f"nutrition v{nutrition.version}")
    return " + ".join(parts) or "nothing"


def review(state: FitState, T: Tracer, tasks, task) -> dict:
    program, nutrition, profile = state.get("program"), state.get("nutrition"), state["profile"]
    count = state.get("review_count", 0)
    result = rules.safety_check("plan", profile, program, nutrition)
    if not result["ok"]:  # the rule engine itself failed: never show an unchecked plan
        T("error", f"safety_check failed: {result['error']}")
        return {"tasks": tg.set_status(tasks, task.id, "failed", result["error"]), "trace": T.events}
    violations: list[Violation] = result["violations"]
    what = _artefacts(program, nutrition)
    T("tool", f"safety_check(kind=plan, {what}) -> {len(violations)} violation(s)",
      {"tool": "safety_check", "rules": result["rules"], "violations": [v.model_dump() for v in violations]})

    if not violations:
        rv = SafetyReview(verdict="approve", checked_rules=result["rules"], revision=count,
                          explanation=f"{what[0].upper() + what[1:]} passed all {len(result['rules'])} rules "
                                      f"({', '.join(result['rules'])}).")
        T("decision", f"APPROVE {what}")
        return {"tasks": tg.set_status(tasks, task.id, "done", "approved"), "review": rv, "review_count": 0,
                "trace": T.events}

    for v in violations:
        T("decision", f"{v.rule} violated: {v.message}")
    exp = _explain(violations, T)
    max_rev = settings()["planning"]["max_revisions"]

    if count >= max_rev:  # escalate: never show a failing plan, ask the user via the planner
        rv = SafetyReview(verdict="escalate", violations=violations, checked_rules=result["rules"],
                          revision=count, explanation=exp.summary)
        for t in tasks:
            if t.type == "approve_plan" and t.status == "pending":
                tasks = tg.set_status(tasks, t.id, "cancelled", "plan still unsafe after max revisions")
        msg = new_msg("safety_reviewer", "planner", "conflict",
                      f"After {count} revisions the plan still breaks a safety rule: {exp.summary} "
                      "How would you like to proceed? (e.g. allow longer sessions, fewer exercises, other days)",
                      {"violations": [v.model_dump() for v in violations]})
        trace_message(T, msg)
        T("decision", f"ESCALATE after {count} revisions")
        return {"tasks": tg.set_status(tasks, task.id, "done", "escalated"), "review": rv,
                "inbox": list(state.get("inbox") or []) + [msg], "trace": T.events}

    # revise: message each owner, add its revise task; the validator inserts review + moves approval
    rv = SafetyReview(verdict="revise", violations=violations, checked_rules=result["rules"], revision=count + 1,
                      explanation=exp.summary)
    inbox = list(state.get("inbox") or [])
    proposals = []
    owners = [o for o in REVISE_TASK if any(v.owner == o for v in violations)]
    for owner in owners:
        mine = [v for v in violations if v.owner == owner]
        msg = new_msg("safety_reviewer", owner, "revise_request",
                      exp.summary if len(owners) == 1 else "; ".join(v.message for v in mine),
                      {"violations": [v.model_dump() for v in mine], "guidance": exp.guidance})
        trace_message(T, msg)
        inbox.append(msg)
        proposals.append(TaskProposal(type=REVISE_TASK[owner],
                                      reason=f"fix {', '.join(sorted({v.rule for v in mine}))}"))
    tasks = tg.set_status(tasks, task.id, "done", f"revise ({len(violations)} violations)")
    res = tg.apply_patch(tasks, PlanPatch(goal_summary="", rationale="safety review failed", add=proposals),
                         triggered_by="safety_reviewer")
    for note in res.notes:
        T("validator", note)
    T("plan", f"added {[t.id for t in res.added]} (revision {count + 1}/{max_rev})")
    return {"tasks": res.tasks, "review": rv, "review_count": count + 1, "inbox": inbox, "trace": T.events}


PAIN_REFERRAL = ("Thanks for telling me. Pain that is sharp, getting worse, swollen, numb or lasting for days "
                 "should be checked by a doctor or physiotherapist before you train that area again. I've paused "
                 "your plan; once you've been checked, tell me what they advised and we'll continue from there.")


def screen_pain(state: FitState, T: Tracer, tasks, task) -> dict:
    """R10: remove the painful exercise from every coming session at once (safe default), or refer."""
    from fitpilot.core import clock
    from fitpilot.core.state import WEEKDAYS, Injury
    from fitpilot.progress import adapt
    from fitpilot.tools import exercises as exlib

    msgs = [m for m in unread(state, "safety_reviewer", {"event"}) if (m.payload or {}).get("type") == "pain_report"]
    inbox = mark_read(list(state.get("inbox") or []), {m.id for m in msgs})
    if not msgs:
        T("info", "no pain report to screen")
        return {"inbox": inbox, "trace": T.events, "tasks": tg.set_status(tasks, task.id, "done", "nothing to screen")}
    ev = msgs[-1].payload
    flags = rules.r10_pain_red_flags(ev.get("text", ""))
    T("tool", f"safety_check(kind=pain) -> red flags: {flags or 'none'}", {"tool": "safety_check", "rule": "R10"})
    if flags:
        T("decision", f"R10 REFER: red-flag words {flags}")
        for t in tasks:
            if t.status in {"pending", "waiting_human"} and t.id != task.id:
                tasks = tg.set_status(tasks, t.id, "cancelled", "user referred after a pain report")
        review = SafetyReview(verdict="refer", checked_rules=["R10"], explanation=PAIN_REFERRAL,
                              violations=[Violation(rule="R10", severity="refer", owner="safety_reviewer",
                                                    message=f"pain report with red flags: {', '.join(flags)}")])
        return {"tasks": tg.set_status(tasks, task.id, "done", "referred (R10)"), "review": review,
                "status": "referred", "inbox": inbox, "trace": T.events,
                "chat": [ChatMsg(role="assistant", agent="safety_reviewer", text=PAIN_REFERRAL)]}

    profile = state["profile"]
    area = ev.get("area")
    if area and not any(i.area == area for i in profile.injuries or []):
        profile = profile.model_copy(update={"injuries": list(profile.injuries or []) +
                                             [Injury(area=area, note=ev.get("text", "")[:120])]})
        T("decision", f"profile: added {area} injury (its joint tags are now excluded everywhere)")
    banned = set(exlib.excluded_tags(profile))
    base = state["program"]
    history = list(state.get("program_history") or [])
    today = clock.today()
    week, day = clock.week_of(state.get("plan_start"), today), clock.weekday_code(today)
    coming = {e.exercise_id for w in base.weeks if w.week >= week for s in w.sessions for e in s.exercises}
    ids = sorted(set(ev.get("exercise_ids") or []) |
                 {i for i in coming if banned & set((exlib.get(i) or {}).get("tags", []))})
    new = adapt.new_version(base, len(history) + 1, f"R10 pain report: {ev.get('text', '')[:80]}", week,
                            WEEKDAYS.index(day))
    slots = adapt.remove_exercises(new, ids, week, day)
    new.diff = adapt.diff_blocks(base, new)
    new.changes_made = [f"removed {', '.join(ids)} from the coming sessions (R10, applied at once for safety)"]
    T("decision", f"R10: removed {ids} from all coming sessions now; v{new.version} is in effect", {"diff": new.diff})
    msg = new_msg("safety_reviewer", "program_designer", "adaptation_proposal",
                  f"Removed {', '.join(ids)} after a pain report; please fill the gaps with safe alternatives.",
                  {"op": "fill_slots", "slots": slots})
    trace_message(T, msg)
    tasks = tg.set_status(tasks, task.id, "done", f"removed {len(ids)} exercise(s)")
    if not any(t.type == "adapt_program" and t.status == "pending" for t in tasks):
        res = tg.apply_patch(tasks, PlanPatch(goal_summary="", rationale="replace removed exercises",
                                              add=[TaskProposal(type="adapt_program", reason="fill R10 gaps")]),
                             triggered_by="safety_reviewer")
        tasks = res.tasks
        for note in res.notes:
            T("validator", note)
    text = (f"I've taken {', '.join((exlib.get(i) or {'name': i})['name'] for i in ids)} out of your plan for now. "
            "The Designer will suggest a replacement for you to approve. If the pain gets worse, feels sharp or "
            "lasts for days, please see a physiotherapist or doctor.")
    return {"tasks": tasks, "profile": profile, "program": new, "program_history": history + [new],
            "approved_version": new.version, "inbox": inbox + [msg], "trace": T.events,
            "chat": [ChatMsg(role="assistant", agent="safety_reviewer", text=text)]}


def reviewer_node(state: FitState) -> dict:
    T = Tracer("safety_reviewer")
    tasks = list(state["tasks"])
    task = tg.get(tasks, state.get("current_task"))
    if task.type == "screen_readiness":
        return screen(state, T, tasks, task)
    if task.type == "screen_pain":
        return screen_pain(state, T, tasks, task)
    return review(state, T, tasks, task)
