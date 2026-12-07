"""Human gate: the only node that pauses the graph.

``interrupt(payload)`` stops the run and saves the state in the checkpointer; the CLI or UI
shows the payload and resumes the graph with ``Command(resume=answer)``. On resume LangGraph
re-runs this node from the top, so nothing before ``interrupt()`` may call an LLM or a tool
with side effects; we only build the payload from state, which is deterministic.
"""
from __future__ import annotations

from langgraph.types import interrupt

from fitpilot.agents.base import new_msg, trace_message
from fitpilot.core.state import ChatMsg, FitState, Pending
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
    text = (f"{' and '.join(ready) or 'The plan'} ready.\n"
            f"Safety review: {review.explanation if review else 'n/a'}\n"
            "Approve, edit (tell me what to change) or reject?")
    return Pending(kind="approval", task_id=task_id, asked_by="human", text=text, topics=["plan"])


def human_node(state: FitState) -> dict:
    T = Tracer("human")
    tasks = list(state.get("tasks") or [])
    pending: Pending | None = state.get("pending")
    if pending is None:
        task = tg.get(tasks, state.get("current_task"))
        pending = approval_pending(state, task.id)

    answer = interrupt(pending.model_dump())          # ---- the graph pauses here ----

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
        return {**out, "tasks": tasks, "approved_version": version or state.get("approved_version"),
                "approved_nutrition_version": n_version, "status": "approved"}

    tasks = tg.set_status(tasks, pending.task_id, "done", f"user chose {decision}")
    if decision == "reject" and not comment:
        chat.append(ChatMsg(role="assistant", agent="planner",
                            text="Okay, I've set this plan aside. Tell me what you'd like instead whenever you're ready."))
        return {**out, "tasks": tasks, "status": "stopped"}
    msg = new_msg("user", "planner", "user_feedback", comment or "start over",
                  {"decision": decision, "version": version, "nutrition_version": n_version})
    trace_message(T, msg)
    return {**out, "tasks": tasks, "inbox": inbox + [msg]}
