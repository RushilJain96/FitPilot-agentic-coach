"""Scheduler: a code step, not an LLM agent (blueprint 3.1; DECISIONS D42).

``schedule_sessions`` compares where the approved plan's coming sessions should be (free slots
around the user's busy time, closest to the preferred time) with what the calendar holds, and
stores the create / move / delete changes as a proposal. The human gate shows the proposal
(``approve_calendar``); only then does ``write_calendar`` call the calendar tool.

Faults: every calendar call is retried (``calendar.retries``). If the calendar stays down, the
sessions are exported to an .ics file instead and the user is told; the plan itself is unaffected.
"""
from __future__ import annotations

from fitpilot.core import clock
from fitpilot.core.config import fault_injected, settings
from fitpilot.core.state import ChatMsg, FitState, TrainingBlock
from fitpilot.core.trace import Tracer
from fitpilot.planning import tasks as tg
from fitpilot.tools import calendar as cal


def program_in_effect(state: FitState) -> TrainingBlock | None:
    v = state.get("approved_version")
    if v:
        return state["program_history"][v - 1]
    return None


def _retrying(T: Tracer, what: str, call) -> dict:
    tries = 1 + settings()["calendar"]["retries"]
    res: dict = {"ok": False, "error": "not called"}
    for attempt in range(1, tries + 1):
        res = call()
        if res.get("ok"):
            if attempt > 1:
                T("info", f"{what}: succeeded on attempt {attempt}")
            return res
        T("error", f"{what} failed (attempt {attempt}/{tries}): {res.get('error')}")
    return res


def _cancel_followers(tasks, task_id: str, note: str):
    """Cancel the calendar gate and write that wait on this proposal."""
    follow = {task_id}
    changed = True
    while changed:
        changed = False
        for t in tasks:
            if t.status == "pending" and t.type in {"approve_calendar", "write_calendar"} \
                    and set(t.depends_on) & follow and t.id not in follow:
                follow.add(t.id)
                changed = True
    for tid in follow - {task_id}:
        tasks = tg.set_status(tasks, tid, "cancelled", note)
    return tasks


def export_fallback(state: FitState, block: TrainingBlock, busy) -> str:
    from fitpilot import exports

    wanted, _ = cal.desired_schedule(block, state["plan_start"], clock.today(), busy,
                                     (state.get("calendar_prefs") or {}).get("preferred_time")
                                     or settings()["calendar"]["preferred_time"])
    path = exports.write_ics(state["user_id"], wanted, block)
    return path.relative_to(exports.ROOT).as_posix() if path.is_relative_to(exports.ROOT) else str(path)


def schedule_sessions(state: FitState, T: Tracer, tasks, task) -> dict:
    block = program_in_effect(state)
    if block is None or not state.get("plan_start"):
        T("decision", "no approved plan to schedule yet")
        return {"tasks": _cancel_followers(tg.set_status(tasks, task.id, "done", "nothing to schedule"),
                                           task.id, "nothing to schedule"), "trace": T.events}
    prefs = state.get("calendar_prefs") or {}
    # reading the calendar is a tool call too: retried, then degraded to an .ics file
    read = _retrying(T, "calendar read", lambda: {"ok": not fault_injected("calendar"),
                                                  "error": "calendar service unavailable (injected fault)"})
    if not read["ok"]:
        path = export_fallback(state, block, [])
        T("decision", f"calendar unavailable: sessions exported to {path} instead (times not checked against "
                      f"busy events)")
        msg = (f"I couldn't reach your calendar, so I saved your sessions as a calendar file instead: {path}. "
               "You can import it into any calendar app. Your plan is unchanged.")
        tasks = _cancel_followers(tg.set_status(tasks, task.id, "done", "calendar unavailable; .ics exported"),
                                  task.id, "calendar unavailable")
        return {"tasks": tasks, "trace": T.events, "chat": [ChatMsg(role="assistant", agent="scheduler", text=msg)]}

    proposal = cal.propose(state["user_id"], block, state["plan_start"], clock.today(), prefs.get("preferred_time"))
    T("tool", f"calendar free_slots (code): plan v{block.version}, preferred {proposal.preferred_time}: "
              f"{len(proposal.changes)} change(s)", {"changes": [c.model_dump() for c in proposal.changes]})
    for u in proposal.unscheduled:
        T("info", f"not scheduled: {u}")
    if not proposal.changes:
        T("decision", f"calendar already matches plan v{block.version}")
        tasks = _cancel_followers(tg.set_status(tasks, task.id, "done", "calendar up to date"),
                                  task.id, "calendar already up to date")
        return {"tasks": tasks, "calendar_proposal": None, "calendar_version": block.version, "trace": T.events}
    T("decision", f"proposed {len(proposal.changes)} calendar change(s) for the user's approval")
    return {"tasks": tg.set_status(tasks, task.id, "done", f"{len(proposal.changes)} change(s) proposed"),
            "calendar_proposal": proposal, "trace": T.events}


def write_calendar(state: FitState, T: Tracer, tasks, task) -> dict:
    proposal = state.get("calendar_proposal")
    user = state["user_id"]
    if proposal is None:
        return {"tasks": tg.set_status(tasks, task.id, "done", "nothing to write"), "trace": T.events}
    done, failed = 0, []
    for ch in proposal.changes:
        what = cal.describe(ch)
        if failed:                    # circuit breaker: the calendar is down, stop hammering it
            failed.append(what)
            continue
        if ch.action == "create":
            call = lambda ch=ch: cal.calendar_tool("create", user, title=ch.title, start=ch.start, end=ch.end,  # noqa: E731
                                                   week=ch.week, session=ch.session, version=proposal.program_version)
        elif ch.action == "move":
            call = lambda ch=ch: cal.calendar_tool("move", user, event_id=ch.event_id, start=ch.start, end=ch.end,  # noqa: E731
                                                   version=proposal.program_version)
        else:
            call = lambda ch=ch: cal.calendar_tool("delete", user, event_id=ch.event_id)  # noqa: E731
        res = _retrying(T, f"calendar {ch.action}", call)
        if res.get("ok"):
            done += 1
            T("tool", f"calendar.{ch.action}: {what}")
        else:
            failed.append(what)
    out = {"calendar_proposal": None, "trace": T.events}
    if failed:
        block = program_in_effect(state)
        since = f"{clock.today().isoformat()}T00:00"
        busy = cal.busy_intervals(cal.get_calendar().events(user, kind="busy", start_from=since)) \
            if not fault_injected("calendar") else []
        path = export_fallback(state, block, busy)
        T("decision", f"calendar write failed after retries; {len(failed) - 1} remaining change(s) not attempted; "
                      f"full schedule exported to {path}")
        text = (f"I updated {done} of {done + len(failed)} calendar entries, but your calendar stopped responding. "
                f"Your full schedule is saved as {path} so nothing is lost; import it, or ask me to try again later.")
        out["tasks"] = tg.set_status(tasks, task.id, "done", f"degraded: {len(failed)} failed, .ics exported")
    else:
        T("decision", f"calendar updated: {done} change(s) for plan v{proposal.program_version}")
        text = f"Your calendar is updated ({done} change(s)) to match plan v{proposal.program_version}."
        out["tasks"] = tg.set_status(tasks, task.id, "done", f"{done} change(s) written")
        out["calendar_version"] = proposal.program_version
        out["calendar_sync"] = True
    out["chat"] = [ChatMsg(role="assistant", agent="scheduler", text=text)]
    return out


def scheduler_node(state: FitState) -> dict:
    T = Tracer("scheduler")
    tasks = list(state["tasks"])
    task = tg.get(tasks, state.get("current_task"))
    if task.type == "write_calendar":
        return write_calendar(state, T, tasks, task)
    return schedule_sessions(state, T, tasks, task)
