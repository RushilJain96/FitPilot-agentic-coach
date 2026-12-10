"""Planner (supervisor) node.

Every agent returns control here. Each visit the Planner:
1. turns new user input or feedback into a task-graph patch (LLM) validated by code;
2. forwards the triggering text to the agents that own the new tasks (typed messages);
3. dispatches the highest-priority ready task to its owner, or ends the run.
"""
from __future__ import annotations

from fitpilot.agents.base import mark_read, new_msg, structured_call, system_prompt, trace_message, unread
from fitpilot.core import clock
from fitpilot.core.llm import LLMError, get_llm
from fitpilot.core.state import (ChatMsg, FitState, IntakeState, Pending, PlanPatch, Task, TaskProposal,
                                 UserProfile)
from fitpilot.core.trace import Tracer, short
from fitpilot.planning import tasks as tg

END = "end"


def _task_graph_text(tasks: list[Task]) -> str:
    """Open tasks in full, finished ones only counted (keeps the prompt small over weeks of coaching)."""
    if not tasks:
        return "(empty: new user)"
    open_ = [t for t in tasks if t.status in tg.OPEN]
    finished = len(tasks) - len(open_)
    lines = [f"- {t.id} [{t.status}] owner={t.owner} deps={t.depends_on} reason={t.reason}" for t in open_]
    recent = [t.id for t in tasks if t.status == "done"][-4:]
    return "\n".join(lines + [f"({finished} finished tasks, most recent: {recent})"])


def _profile_text(state: FitState) -> str:
    p = state.get("profile") or UserProfile()
    known = {k: v for k, v in p.model_dump().items() if v not in (None, [], "")}
    return short(known, 600) if known else "(nothing known yet)"


def describe_event(ev: dict) -> str:
    t = ev["type"]
    if t == "weekly_checkin":
        note = f" They wrote: \"{ev['text']}\"" if ev.get("text") else ""
        return f"End of week {ev['week']}: weekly check-in (the week's training and wellness logs are stored).{note}"
    if t == "missed_session":
        offer = f"; the user offers {', '.join(ev['offer_days'])}" if ev.get("offer_days") else ""
        return f"User missed '{ev['session']}' ({ev['day']}, week {ev['week']}){offer}. They said: \"{ev.get('text', '')}\""
    if t == "travel":
        return (f"User travels in week {ev['week']} with only {', '.join(ev['equipment'])}. "
                f"They said: \"{ev.get('text', '')}\"")
    if t == "pain_report":
        return (f"Pain report after training (area: {ev.get('area') or 'unknown'}; exercises: "
                f"{', '.join(ev.get('exercise_ids') or []) or 'unknown'}). They said: \"{ev.get('text', '')}\"")
    return str(ev)


def default_event_patch(ev: dict) -> PlanPatch:
    """Code fallback when the Planner LLM is unavailable: the standard response to each event type."""
    t = ev["type"]
    if t == "weekly_checkin":
        add = [TaskProposal(type="weekly_review", reason="weekly check-in")]
    elif t == "pain_report":
        add = [TaskProposal(type="screen_pain", reason="R10: pain must be screened first"),
               TaskProposal(type="adapt_program", reason="replace the removed exercise", after=["screen_pain"])]
    else:
        add = [TaskProposal(type="adapt_program", reason=f"adjust the coming week for the {t.replace('_', ' ')}")]
    return PlanPatch(goal_summary="", add=add, rationale=f"Standard response to a {t} event.")


def _llm_patch(state: FitState, tracer: Tracer, trigger: str, text: str, tasks: list[Task],
               fallback: PlanPatch | None = None) -> PlanPatch:
    program = state.get("program")
    user = (f"Trigger: {trigger}\nUser text: {text}\n\nKnown profile: {_profile_text(state)}\n"
            f"Current plan version: {program.version if program else 'none'}\n"
            f"Current nutrition plan version: {state['nutrition'].version if state.get('nutrition') else 'none'}\n"
            f"Current task graph:\n{_task_graph_text(tasks)}\n\nTask catalogue:\n{tg.catalog_for_prompt()}\n\n"
            "Return the PlanPatch.")
    try:
        patch = structured_call(get_llm(), "planner", system_prompt("planner"), user, PlanPatch)
        tracer("llm", f"planner proposed {[p.type for p in patch.add]} cancel={patch.cancel_types}: "
                      f"{short(patch.rationale, 200)}")
        return patch
    except LLMError as exc:
        tracer("error", f"planner LLM failed ({short(str(exc), 120)}); using fallback plan", {"error": str(exc)[:800]})
        if fallback is not None:
            return fallback
        if not tasks:
            return tg.default_onboarding_patch(text)
        return PlanPatch(goal_summary="", add=[], rationale="fallback: no change")


def _forward(text: str, added: list[Task], inbox: list, tracer: Tracer, is_feedback: bool) -> list:
    """Send the user's words to the agents that must act on them (typed messages, see D03)."""
    owners = {t.owner for t in added}
    msgs = []
    if "intake" in owners:
        msgs.append(new_msg("planner", "intake", "user_request", text))
    if is_feedback and "program_designer" in owners:
        msgs.append(new_msg("planner", "program_designer", "user_feedback", text))
    if is_feedback and "nutrition" in owners:
        msgs.append(new_msg("planner", "nutrition", "user_feedback", text))
    for m in msgs:
        trace_message(tracer, m)
    return inbox + msgs


def planner_node(state: FitState) -> dict:
    T = Tracer("planner")
    out: dict = {}
    tasks = list(state.get("tasks") or [])
    inbox = list(state.get("inbox") or [])
    chat: list[ChatMsg] = []

    if "profile" not in state:  # first visit: initialise the shared state
        out.update(profile=UserProfile(), intake=IntakeState(), program=None, program_history=[], review=None,
                   review_count=0, approved_version=None, pending=None, nutrition=None, nutrition_history=[],
                   approved_nutrition_version=None)
        T("info", "new user: state initialised")

    if state.get("status") in {"referred"}:
        return {**out, "next": END, "trace": T.events}

    # ---- 1. new free-text input from the user
    text = state.get("user_input")
    if text:
        out["user_input"] = None
        out["review_count"] = 0
        chat.append(ChatMsg(role="user", text=text))
        trigger = "new goal" if not tasks else "user message while a plan exists"
        patch = _llm_patch(state, T, trigger, text, tasks)
        if not tasks:
            out["goal_summary"] = patch.goal_summary
            if not any(p.type == "gather_requirements" for p in patch.add):
                patch.add.insert(0, TaskProposal(type="gather_requirements", reason="every new user needs a profile"))
                T("validator", "inserted gather_requirements: every new user starts with intake")
        tasks, inbox = _apply(tasks, patch, inbox, T, text, "user" if tasks else "goal", chat)

    # ---- 1b. a progress event (weekly check-in, missed session, travel, pain report)
    event = state.get("event")
    if event:
        today = clock.today()
        week = clock.week_of(state.get("plan_start"), today)
        out.update(event=None, today=today.isoformat(), current_week=week, review_count=0)
        desc = describe_event(event)
        T("info", f"event on {today.isoformat()} (week {week}, {clock.weekday_code(today)}): {desc}")
        if event["type"] != "weekly_checkin":
            chat.append(ChatMsg(role="user", text=event.get("text", desc)))
        patch = _llm_patch(state, T, f"event: {event['type']}", desc, tasks, fallback=default_event_patch(event))
        try:
            res = tg.apply_patch(tasks, patch, triggered_by=f"event:{event['type']}")
        except ValueError as exc:
            T("error", f"patch rejected: {exc}; using the standard response to this event (D63)")
            try:
                res = tg.apply_patch(tasks, default_event_patch(event), triggered_by=f"event:{event['type']}")
            except ValueError:
                res = None
        if res is not None:
            for note in res.notes:
                T("validator", note)
            T("plan", f"added {[t.id for t in res.added]}: {short(patch.rationale, 160)}",
              {"added": [t.model_dump() for t in res.added], "rationale": patch.rationale})
            tasks = res.tasks
            for owner in sorted({t.owner for t in res.added} - {"human", "planner", "intake"}):
                msg = new_msg("planner", owner, "event", desc, {**event, "week_now": week, "today": today.isoformat()})
                trace_message(T, msg)
                inbox = inbox + [msg]

    # ---- 2. messages addressed to the planner (approval feedback, escalations, answers)
    for msg in unread({"inbox": inbox}, "planner"):
        inbox = mark_read(inbox, {msg.id})
        trace_message(T, msg)
        if msg.kind == "conflict":
            out["pending"] = Pending(kind="question", task_id="planner", asked_by="planner",
                                     text=msg.text, topics=["conflict"])
            out.update(tasks=tasks, inbox=inbox, next="human", status="awaiting_user")
            T("route", "asking the user how to resolve a conflict -> human")
            return {**out, "chat": chat, "trace": T.events}
        patch = _llm_patch(state, T, f"user feedback ({(msg.payload or {}).get('decision', msg.kind)})",
                           msg.text, tasks,
                           fallback=tg.default_feedback_patch(msg.text, state.get("program") is not None,
                                                              state.get("nutrition") is not None))
        out["review_count"] = 0   # new direction from the user: the designer gets fresh revision attempts
        tasks, inbox = _apply(tasks, patch, inbox, T, msg.text, "feedback", chat)

    out.update(tasks=tasks, inbox=inbox)

    # ---- 3. dispatch
    pending = out.get("pending", state.get("pending"))
    if pending is not None:
        T("route", f"waiting for the user ({pending.kind}) -> human")
        return {**out, "next": "human", "status": "awaiting_user", "chat": chat, "trace": T.events}

    while blocked := tg.blocked(tasks):   # repeat: cancelling one task can block the next in the chain
        for t in blocked:
            tasks = tg.set_status(tasks, t.id, "cancelled", "a dependency failed or was cancelled")
            T("validator", f"cancelled {t.id}: a dependency failed or was cancelled")
    out["tasks"] = tasks

    nxt = tg.next_ready(tasks)
    if nxt is None and not any(t.status in tg.OPEN for t in tasks):
        tasks = _close_goal_gap(state, tasks, T)       # re-plan if the user's goal is not met yet
        out["tasks"] = tasks
        nxt = tg.next_ready(tasks)
    if nxt is None:
        open_tasks = [t for t in tasks if t.status in tg.OPEN]
        if open_tasks:
            T("error", f"no task can run but {len(open_tasks)} are open: {[t.id for t in open_tasks]}")
            return {**out, "next": END, "status": "failed", "chat": chat, "trace": T.events}
        T("route", "all tasks finished -> end")
        approved = state.get("approved_version") or state.get("approved_nutrition_version")
        if any(t.status == "failed" for t in tasks) and not approved:
            status = "failed"
        else:
            status = "approved" if approved else state.get("status", "planning")
        return {**out, "next": END, "status": status, "current_task": None, "chat": chat, "trace": T.events}

    out["tasks"] = tg.set_status(tasks, nxt.id, "in_progress")
    T("route", f"next: {nxt.id} -> {nxt.owner} ({nxt.reason})", {"task": nxt.id})
    return {**out, "next": nxt.owner, "current_task": nxt.id, "status": "planning", "chat": chat,
            "trace": T.events}


def goal_gaps(state: FitState, tasks: list[Task]) -> list[tuple[str, str]]:
    """What the user asked for that no task has produced or will produce: (task type, why).
    Each gap is filled at most once (a task of that type, in any status, closes it), so this cannot loop."""
    if state.get("status") == "referred" or not tasks:
        return []
    types = {t.type for t in tasks}
    if any(t.type == "screen_readiness" and t.status == "failed" for t in tasks):
        return []
    first_words = next((m.text for m in state.get("chat") or [] if m.role == "user"), "").lower()
    gaps = []
    if state.get("program") is None and not types & {"design_program", "plan_nutrition"}:   # nutrition-only is a choice
        gaps.append(("design_program", "the user asked for a training plan, but none has been designed"))
    if state.get("nutrition") is None and "plan_nutrition" not in types and \
            any(w in first_words for w in tg.NUTRITION_WORDS):
        gaps.append(("plan_nutrition", "the user asked about food, but no nutrition plan has been made"))
    return gaps


def _close_goal_gap(state: FitState, tasks: list[Task], T: Tracer) -> list[Task]:
    """Goal check before ending (re-planning): every task can be done while the goal is not, e.g. when the
    Planner LLM only listed the first steps. The LLM is asked again with the gap stated; code then makes sure
    each missing step is in the patch, so a forgetful model cannot end the run without a plan."""
    gaps = goal_gaps(state, tasks)
    if not gaps:
        return tasks
    why = "; ".join(g[1] for g in gaps)
    T("decision", f"goal check: all tasks are done but the goal is not met ({why}); re-planning")
    default = PlanPatch(goal_summary="", rationale=f"Goal not met: {why}.",
                        add=[TaskProposal(type=t, reason=r) for t, r in gaps])
    patch = _llm_patch(state, T, "goal check: all tasks are done but the goal is not met", why, tasks,
                       fallback=default)
    proposed = {p.type for p in patch.add}
    for t, r in gaps:
        if t not in proposed:
            patch.add.append(TaskProposal(type=t, reason=r))
            T("validator", f"inserted {t}: {r} (the planner did not add it)")
    try:
        res = tg.apply_patch(tasks, patch, triggered_by="goal_check")
    except ValueError as exc:
        T("error", f"patch rejected: {exc}")
        return tasks
    for note in res.notes:
        T("validator", note)
    T("plan", f"added {[t.id for t in res.added]}: {short(patch.rationale, 160)}",
      {"added": [t.model_dump() for t in res.added], "rationale": patch.rationale})
    return res.tasks


def _apply(tasks: list[Task], patch: PlanPatch, inbox: list, T: Tracer, text: str, triggered_by: str,
           chat: list[ChatMsg]) -> tuple[list[Task], list]:
    """Validate + apply a patch, log the validator's decisions, forward the user's words."""
    try:
        res = tg.apply_patch(tasks, patch, triggered_by=triggered_by)
    except ValueError as exc:  # cycle: refuse the whole patch
        T("error", f"patch rejected: {exc}")
        if any(t.status in tg.OPEN for t in tasks) or triggered_by != "goal":
            return tasks, inbox
        # nothing else would run: fall back to the coded standard plan instead of ending with no work (D63)
        patch = tg.default_onboarding_patch(text)
        T("validator", "using the standard onboarding plan instead of the rejected patch")
        res = tg.apply_patch(tasks, patch, triggered_by=triggered_by)
    for note in res.notes:
        T("validator", note)
    if res.added:
        T("plan", f"added {[t.id for t in res.added]}: {short(patch.rationale, 160)}",
          {"added": [t.model_dump() for t in res.added], "rationale": patch.rationale})
    elif patch.rationale:
        chat.append(ChatMsg(role="assistant", agent="planner", text=patch.rationale))
    inbox = _forward(text, res.added, inbox, T, is_feedback=triggered_by != "goal")
    return res.tasks, inbox
