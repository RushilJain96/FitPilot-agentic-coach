"""Safety Reviewer agent.

The verdict comes from the rule engine (code). The LLM only turns violations into a readable
explanation and concrete guidance for the agent that must revise. The reviewer then changes
the task graph itself: it adds a revise task (the validator adds the new review and moves the
approval behind it), or escalates to the Planner after max_revisions.
"""
from __future__ import annotations

from fitpilot.agents.base import new_msg, structured_call, system_prompt, trace_message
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


def reviewer_node(state: FitState) -> dict:
    T = Tracer("safety_reviewer")
    tasks = list(state["tasks"])
    task = tg.get(tasks, state.get("current_task"))
    if task.type == "screen_readiness":
        return screen(state, T, tasks, task)
    return review(state, T, tasks, task)
