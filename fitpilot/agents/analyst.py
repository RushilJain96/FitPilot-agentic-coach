"""Progress Analyst agent: the weekly check-in.

Code computes the signals (fitpilot/progress/analytics.py). The LLM reads them through the
``progress_analytics`` tool, retrieves evidence, chooses adaptations and explains them in plain
words. The policy (code) drops any adaptation the detected signals do not allow. Accepted
adaptations go as ``adaptation_proposal`` messages to the Designer and the Nutrition Coach, and
the Analyst adds their tasks to the plan itself (re-planning); review and approval follow.
"""
from __future__ import annotations

import json
from datetime import date, timedelta

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from fitpilot.agents.base import mark_read, new_msg, run_tool_loop, system_prompt, trace_message, unread
from fitpilot.core import clock
from fitpilot.core.config import fault_injected
from fitpilot.core.llm import LLMError, get_llm
from fitpilot.core.state import (ChatMsg, FitState, PlanPatch, Signal, TaskProposal, WeeklyReview)
from fitpilot.core.trace import Tracer, short
from fitpilot.planning import tasks as tg
from fitpilot.progress import analytics, policy
from fitpilot.progress.store import get_store
from fitpilot.tools import exercises as exlib
from fitpilot.tools import knowledge as kb


class AnalyticsArgs(BaseModel):
    week: int = Field(description="The week to analyse (the one that just ended)")


def make_progress_analytics_tool(state: FitState, week_now: int) -> StructuredTool:
    def progress_analytics(week: int) -> dict:
        if fault_injected("progress_analytics"):
            return {"ok": False, "error": "log store unavailable (injected fault)"}
        week = min(max(1, week), week_now)
        try:
            return {"ok": True, "error": None, **compute(state, week)}
        except Exception as exc:          # tools never raise
            return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

    return StructuredTool.from_function(
        progress_analytics, name="progress_analytics", args_schema=AnalyticsArgs,
        description=("Adherence, best e1RM per main lift per week, recovery (vs the user's baseline), weekly "
                     "body-weight change vs target, and the detected signals, for one week of logs."))


def compute(state: FitState, week: int) -> dict:
    start = date.fromisoformat(state["plan_start"])
    first = start + timedelta(days=7 * (week - 1))
    today = clock.today()
    dates = [(first + timedelta(days=i)).isoformat() for i in range(7) if first + timedelta(days=i) <= today]
    nutrition = state.get("nutrition")
    target = nutrition.targets.weekly_change_kg if nutrition is not None else None
    return analytics.analyse(get_store(), state["user_id"], week, dates, target, not_comparable_weeks(state))


def not_comparable_weeks(state: FitState) -> set[int]:
    """Deload, reduced-volume and travel weeks: lighter or different work, so no plateau judgement."""
    program = state.get("program")
    if program is None:
        return set()
    return {w.week for w in program.weeks
            if w.equipment_override or any(k in w.focus for k in ("Deload", "Reduced", "Travel"))}


def _context(state: FitState, week: int, note: str | None = None, conflicts: list[dict] | None = None) -> str:
    program = state["program"]
    mains = sorted({e.exercise_id for s in program.sessions for e in s.exercises if e.role == "main"})
    extra = []
    if note:
        extra.append(f"The user's check-in note: \"{note}\"")
    for c in conflicts or []:
        extra.append(f"CONFLICTING INFORMATION ({c['topic']}): the user says '{c['said']}', but the logs show "
                     f"{c['logs']}. Priority rule: {c['rule']}. Do not propose more training volume; mention "
                     "the disagreement kindly in the summary.")
    return "\n\n".join(extra + [
        f"User goal: {state['profile'].goal}; experience: {state['profile'].experience}",
        f"Week {week} of the 4-week block just ended. Main lifts: "
        + ", ".join(f"{m} ({(exlib.get(m) or {'name': m})['name']})" for m in mains),
        "Adaptation policy (signal: allowed adaptation types):\n" + policy.policy_for_prompt(),
        "Call progress_analytics for this week and retrieve_knowledge for the decisions you will make; then "
        "return a WeeklyReview. Use 'continue' (or no adaptations) if the only signal is on_track.",
    ])


def _summary_from_signals(signals: list[Signal]) -> str:
    return " ".join(s.detail[0].upper() + s.detail[1:] + "." for s in signals)


def analyst_node(state: FitState) -> dict:
    T = Tracer("progress_analyst")
    tasks = list(state["tasks"])
    task = tg.get(tasks, state.get("current_task"))
    msgs = unread(state, "progress_analyst", {"event"})
    inbox = mark_read(list(state.get("inbox") or []), {m.id for m in msgs})
    week = next((m.payload.get("week") for m in reversed(msgs) if (m.payload or {}).get("type") == "weekly_checkin"),
                state.get("current_week") or 1)

    analysis = compute(state, week)
    signals = [Signal(**s) for s in analysis["signals"]]
    T("tool", f"analytics (code) week {week}: " + "; ".join(f"{s.type}" + (f"[{s.target}]" if s.target else "")
                                                         for s in signals), {"analysis": analysis})
    note = next(((m.payload or {}).get("text") for m in reversed(msgs)
                 if (m.payload or {}).get("type") == "weekly_checkin" and (m.payload or {}).get("text")), None)
    conflicts = analytics.self_report_conflicts(note, signals)
    for c in conflicts:
        T("decision", f"conflicting information ({c['topic']}): user says '{c['said']}' but logs show {c['logs']}; "
                      f"{c['rule']}", {"conflict": c})
    kb_log: list[dict] = []
    tools = [make_progress_analytics_tool(state, week), kb.make_retrieve_knowledge_tool(kb_log)]
    try:
        review = run_tool_loop(get_llm(), "progress_analyst", system_prompt("progress_analyst"),
                               _context(state, week, note, conflicts), tools, WeeklyReview, T)
        T("llm", f"proposed {[a.type + (f'[{a.target}]' if a.target else '') for a in review.adaptations]}: "
                 f"{short(review.summary, 140)}")
    except LLMError as exc:
        T("error", f"analyst LLM failed ({short(str(exc), 100)}); using the policy defaults", {"error": str(exc)[:800]})
        changes = analysis["weight_change_per_week"]
        review = WeeklyReview(summary=_summary_from_signals(signals),
                              adaptations=policy.default_adaptations(signals, analysis["weight_target_per_week"],
                                                                     changes[-1] if changes else None))

    accepted, notes = policy.validate(review.adaptations, signals)
    for n in analysis.get("notes", []):
        T("info", n)
    last_week = max(w.week for w in state["program"].weeks)
    block_bound = [a for a in accepted if policy.OWNER[a.type] == "program_designer"]
    if week >= last_week and block_bound:
        notes.append(f"week {week} is the last week of the block: no training weeks left to change "
                     f"({', '.join(a.type for a in block_bound)} left for the next block's planning)")
        accepted = [a for a in accepted if a not in block_bound]
        review.summary += " That was the last week of this training block, so the program itself doesn't change now."
    for n in notes:
        T("validator", f"policy: {n}")
    retrieved = kb.retrieved_ids(kb_log)
    for a in accepted:
        if a.citation is None or a.citation.source_id not in retrieved:
            cites = kb.fallback_citations([policy.DECISION[a.type]], kb_log)
            if cites:
                a.citation = cites[0].model_copy(update={"decision": policy.DECISION[a.type]})
                T("validator", f"{a.type}: cited {a.citation.source_id} (the proposal had no retrieved source)")
    retrieved = kb.retrieved_ids(kb_log)

    if conflicts:   # said by code, so the user always hears which side won and why, whatever the LLM wrote
        review.summary += " " + " ".join(
            f"You mentioned '{c['said']}', but your logs show {c['logs']}. When the two disagree I go by the logs: "
            f"{c['rule'].split(':')[0].split(' (')[0]}." for c in conflicts)
    chat = [ChatMsg(role="assistant", agent="progress_analyst", text=f"Week {week} check-in: {review.summary}")]
    by_owner: dict[str, list] = {}
    for a in accepted:
        owner = policy.OWNER[a.type]
        if owner:
            by_owner.setdefault(owner, []).append(a)
    proposals = []
    for owner, items in by_owner.items():
        msg = new_msg("progress_analyst", owner, "adaptation_proposal",
                      "; ".join(f"{a.type}{f' {a.target}' if a.target else ''}: {a.evidence}" for a in items),
                      {"adaptations": [a.model_dump() for a in items], "apply_from_week": week + 1,
                       "retrieved_ids": retrieved, "week": week})
        trace_message(T, msg)
        inbox.append(msg)
        proposals.append(TaskProposal(type="adapt_program" if owner == "program_designer" else "adapt_nutrition",
                                      reason=f"week {week} check-in: {', '.join(a.type for a in items)}"))
    tasks = tg.set_status(tasks, task.id, "done", f"week {week}: {len(accepted)} adaptation(s)")
    if proposals:
        res = tg.apply_patch(tasks, PlanPatch(goal_summary="", rationale="weekly check-in", add=proposals),
                             triggered_by="progress_analyst")
        for note in res.notes:
            T("validator", note)
        T("plan", f"added {[t.id for t in res.added]} (week {week} adaptations)")
        tasks = res.tasks
    else:
        T("decision", f"week {week}: no adaptation needed; continue the plan")
    return {"tasks": tasks, "inbox": inbox, "chat": chat, "trace": T.events}
