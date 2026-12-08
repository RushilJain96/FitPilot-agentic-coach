"""Human gate: the only node that pauses the graph.

``interrupt(payload)`` stops the run and saves the state in the checkpointer; the CLI or UI
shows the payload and resumes the graph with ``Command(resume=answer)``. On resume LangGraph
re-runs this node from the top, so nothing before ``interrupt()`` may call an LLM or a tool
with side effects; we only build the payload from state, which is deterministic.
"""
from __future__ import annotations

import re

from langgraph.types import interrupt

from fitpilot.agents.base import new_msg, trace_message
from fitpilot.core import clock
from fitpilot.core.state import ChatMsg, FitState, Pending, PlanPatch, TaskProposal
from fitpilot.core.trace import Tracer, short
from fitpilot.planning import tasks as tg


def approval_pending(state: FitState, task_id: str) -> Pending:
    program, nutrition, review = state.get("program"), state.get("nutrition"), state.get("review")
    ready = []
    if program is not None:
        ready.append(f"Training plan v{program.version} ({program.split_id})")
    if nutrition is not None:
        t = nutrition.targets
        ready.append(f"nutrition plan v{nutrition.version} ({t.kcal} kcal, {t.protein_g} g protein)")
    changes = []
    if program is not None and program.version != state.get("approved_version") and program.diff:
        changes += [f"Program v{program.version} ({program.reason}):"] + [f"  - {d}" for d in program.diff[:12]]
        if len(program.diff) > 12:
            changes.append(f"  ... and {len(program.diff) - 12} more")
    if nutrition is not None and nutrition.version != state.get("approved_nutrition_version") and nutrition.diff:
        changes += [f"Nutrition v{nutrition.version} ({nutrition.reason}):"] + [f"  - {d}" for d in nutrition.diff]
    text = (f"{' and '.join(ready) or 'The plan'} ready.\n"
            + ("Changes:\n" + "\n".join(changes) + "\n" if changes else "")
            + f"Safety review: {review.explanation if review else 'n/a'}\n"
            "Approve, edit (tell me what to change) or reject?")
    return Pending(kind="approval", task_id=task_id, asked_by="human", text=text, topics=["plan"])


def calendar_pending(state: FitState, task_id: str) -> Pending:
    from fitpilot.tools import calendar as cal

    prop = state["calendar_proposal"]
    lines = [f"  - {cal.describe(c)}" for c in prop.changes[:16]]
    if len(prop.changes) > 16:
        lines.append(f"  ... and {len(prop.changes) - 16} more")
    lines += [f"  ! {u}" for u in prop.unscheduled]
    text = (f"Calendar changes for plan v{prop.program_version} (preferred start {prop.preferred_time}):\n"
            + "\n".join(lines) + "\nApprove, edit (e.g. 'mornings at 7:00') or reject (keep my calendar out of it)?")
    return Pending(kind="approval", task_id=task_id, asked_by="scheduler", text=text, topics=["calendar"])


WORD_TIMES = {"early": "06:30", "morning": "07:00", "lunch": "12:00", "noon": "12:00", "afternoon": "15:00",
              "evening": "18:00", "night": "19:30"}


def parse_time(text: str) -> str | None:
    """'7:30', '7am', '18:00', 'mornings' -> 'HH:MM' (code, so it is predictable)."""
    m = re.search(r"\b(\d{1,2})(?::(\d{2}))?\s*(am|pm)?\b", text.lower())
    if m and (m.group(2) or m.group(3)):
        h, mm = int(m.group(1)), int(m.group(2) or 0)
        if m.group(3) == "pm" and h < 12:
            h += 12
        if m.group(3) == "am" and h == 12:
            h = 0
        if 0 <= h < 24 and 0 <= mm < 60:
            return f"{h:02d}:{mm:02d}"
    for word, t in WORD_TIMES.items():
        if word in text.lower():
            return t
    return None


def calendar_answer(state: FitState, T: Tracer, tasks, pending: Pending, answer) -> dict:
    decision = (answer or {}).get("decision", "reject") if isinstance(answer, dict) else str(answer)
    comment = (answer or {}).get("comment", "") if isinstance(answer, dict) else ""
    T("human", f"calendar changes: {decision.upper()}" + (f" - '{short(comment, 100)}'" if comment else ""))
    chat = [ChatMsg(role="assistant", agent="scheduler", text=pending.text),
            ChatMsg(role="user", text=f"[{decision}] {comment}".strip())]
    out = {"pending": None, "chat": chat, "trace": T.events}
    if decision == "approve":
        return {**out, "tasks": tg.set_status(tasks, pending.task_id, "done", "calendar changes approved")}
    # edit or reject: the pending write is cancelled (it depends on this approval)
    tasks = tg.set_status(tasks, pending.task_id, "cancelled", f"user chose {decision}")
    if decision == "edit":
        when = parse_time(comment)
        if when:
            res = tg.apply_patch(tasks, PlanPatch(goal_summary="", rationale="user asked for other times",
                                                  add=[TaskProposal(type="schedule_sessions",
                                                                    reason=f"user prefers {when}")]),
                                 triggered_by="user")
            for note in res.notes:
                T("validator", note)
            chat.append(ChatMsg(role="assistant", agent="scheduler", text=f"Okay, I'll look for times around {when}."))
            return {**out, "tasks": res.tasks, "calendar_prefs": {**(state.get("calendar_prefs") or {}),
                                                                  "preferred_time": when}, "calendar_proposal": None}
        chat.append(ChatMsg(role="assistant", agent="scheduler",
                            text="I can change the time of day, e.g. 'mornings at 7:00' or 'evenings'. "
                                 "Nothing was written to your calendar."))
        return {**out, "tasks": tasks, "calendar_proposal": None}
    chat.append(ChatMsg(role="assistant", agent="scheduler",
                        text="Okay, I won't touch your calendar. You can still export the sessions as an .ics file "
                             "(`fitpilot export`)."))
    T("decision", "calendar sync turned off by the user")
    return {**out, "tasks": tasks, "calendar_sync": False, "calendar_proposal": None}


def _schedule_after_approval(state: FitState, tasks, version: int | None, T: Tracer):
    """A newly approved program goes to the Scheduler (unless the user turned calendar sync off)."""
    if version is None or state.get("calendar_sync") is False or version == state.get("calendar_version"):
        return tasks
    res = tg.apply_patch(tasks, PlanPatch(goal_summary="", rationale="approved plan goes in the calendar",
                                          add=[TaskProposal(type="schedule_sessions",
                                                            reason=f"plan v{version} approved")]),
                         triggered_by="human")
    for note in res.notes:
        T("validator", note)
    T("plan", f"added {[t.id for t in res.added]} (schedule the approved plan)")
    return res.tasks


def human_node(state: FitState) -> dict:
    T = Tracer("human")
    tasks = list(state.get("tasks") or [])
    pending: Pending | None = state.get("pending")
    task = tg.get(tasks, state.get("current_task"))
    if pending is None and task is not None and task.type == "approve_calendar":
        if state.get("calendar_proposal") is None:
            T("info", "no calendar changes to approve")
            return {"tasks": tg.set_status(tasks, task.id, "done", "nothing to approve"), "trace": T.events}
        pending = calendar_pending(state, task.id)
    if pending is None:
        program, nutrition = state.get("program"), state.get("nutrition")
        nothing_new = ((program is None or program.version == state.get("approved_version")) and
                       (nutrition is None or nutrition.version == state.get("approved_nutrition_version")))
        if nothing_new and (state.get("approved_version") or state.get("approved_nutrition_version")):
            T("info", "nothing new to approve; skipping the approval gate")
            return {"tasks": tg.set_status(tasks, task.id, "done", "nothing new"), "trace": T.events}
        pending = approval_pending(state, task.id)

    answer = interrupt(pending.model_dump())          # ---- the graph pauses here ----

    if pending.kind == "approval" and "calendar" in pending.topics:
        return calendar_answer(state, T, tasks, pending, answer)

    chat = [ChatMsg(role="assistant", agent=pending.asked_by, text=pending.text)]
    inbox = list(state.get("inbox") or [])

    if pending.kind == "question":
        text = answer if isinstance(answer, str) else str(answer.get("text", ""))
        chat.append(ChatMsg(role="user", text=text))
        msg = new_msg("user", pending.asked_by, "answer", text)
        trace_message(T, msg)
        if tg.get(tasks, pending.task_id):
            tasks = tg.set_status(tasks, pending.task_id, "pending")
        return {"pending": None, "inbox": inbox + [msg], "tasks": tasks, "chat": chat, "trace": T.events}

    # approval
    decision = (answer or {}).get("decision", "reject") if isinstance(answer, dict) else str(answer)
    comment = (answer or {}).get("comment", "") if isinstance(answer, dict) else ""
    program, nutrition = state.get("program"), state.get("nutrition")
    version = program.version if program is not None else None
    n_version = nutrition.version if nutrition is not None else None
    label = " + ".join(x for x in [f"plan v{version}" if version else "", f"nutrition v{n_version}" if n_version else ""] if x)
    T("human", f"{label}: {decision.upper()}" + (f" - '{short(comment, 100)}'" if comment else ""))
    chat.append(ChatMsg(role="user", text=f"[{decision}] {comment}".strip()))
    out = {"pending": None, "chat": chat, "trace": T.events}

    if decision == "approve":
        tasks = tg.set_status(tasks, pending.task_id, "done", f"approved {label}")
        chat.append(ChatMsg(role="assistant", agent="planner", text=f"Approved: {label}."))
        extra = {}
        if not state.get("plan_start"):           # the block starts on the next Monday (or today if Monday)
            extra["plan_start"] = clock.next_monday(clock.today()).isoformat()
            T("info", f"plan starts {extra['plan_start']}")
        if version is not None and version != state.get("approved_version"):
            tasks = _schedule_after_approval({**state, **extra}, tasks, version, T)
        return {**out, **extra, "tasks": tasks, "approved_version": version or state.get("approved_version"),
                "approved_nutrition_version": n_version, "status": "approved"}

    # an adaptation the user does not want: go back to the plan in effect
    if state.get("approved_version") and program is not None and program.version != state["approved_version"]:
        kept = state["program_history"][state["approved_version"] - 1]
        out["program"] = kept
        out["status"] = "approved"
        chat.append(ChatMsg(role="assistant", agent="planner", text=f"Okay, keeping plan v{kept.version}."))
        T("decision", f"user declined v{program.version}; plan v{kept.version} stays in effect")
    if state.get("approved_nutrition_version") and nutrition is not None \
            and nutrition.version != state["approved_nutrition_version"]:
        out["nutrition"] = state["nutrition_history"][state["approved_nutrition_version"] - 1]
        out["status"] = "approved"

    tasks = tg.set_status(tasks, pending.task_id, "done", f"user chose {decision}")
    if decision == "reject" and not comment and out.get("status") == "approved":
        return {**out, "tasks": tasks}
    if decision == "reject" and not comment:
        chat.append(ChatMsg(role="assistant", agent="planner",
                            text="Okay, I've set this plan aside. Tell me what you'd like instead whenever you're ready."))
        return {**out, "tasks": tasks, "status": "stopped"}
    msg = new_msg("user", "planner", "user_feedback", comment or "start over",
                  {"decision": decision, "version": version, "nutrition_version": n_version})
    trace_message(T, msg)
    return {**out, "tasks": tasks, "inbox": inbox + [msg]}
