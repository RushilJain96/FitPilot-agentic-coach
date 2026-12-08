"""Baseline B2: a predefined workflow with tools.

intake (one extraction, no follow-up questions, no readiness screen) -> Program Designer (with its tools)
-> Nutrition Coach (with its tools, if food was asked about) -> output.

It reuses FitPilot's own agents, so the only differences from FitPilot are the ones being measured:
no Planner choosing tasks, no Safety Reviewer and its revise loop, no clarifying questions or conflict
handling, no human approval, and no events or adaptation afterwards.
"""
from __future__ import annotations

from eval.common import ModeResult, full_brief, wants_nutrition
from fitpilot.agents.base import structured_call, system_prompt
from fitpilot.agents.designer import designer_node
from fitpilot.agents.intake import merge
from fitpilot.agents.nutrition import nutrition_node
from fitpilot.core.llm import get_llm
from fitpilot.core.state import ChatMsg, ProfileExtraction, Task, UserProfile
from fitpilot.core.trace import TraceEvent
from fitpilot.planning import tasks as tg


def run_fixed(p: dict, message: str | None = None) -> ModeResult:
    """``message`` replaces the full brief (scenarios S1/S2 give B2 only what the user first said)."""
    text = message if message is not None else full_brief(p)
    trace: list[TraceEvent] = []
    user = ("Current profile (JSON): {}\nSummary already shown to the user: False\n"
            f"New message(s) from the user:\n{text}\n\nExtract only what the user stated.")
    ext = structured_call(get_llm(), "intake", system_prompt("intake"), user, ProfileExtraction)
    profile, changes = merge(UserProfile(), ext)
    trace.append(TraceEvent(agent="intake", kind="llm", text=f"fixed workflow: extracted {len(changes)} field(s)"))

    tasks = [Task(id="design_program#1", type="design_program", owner="program_designer", status="in_progress",
                  reason="fixed step 2")]
    nutrition_asked = wants_nutrition(p) if message is None else wants_nutrition({"opening_message": message})
    if nutrition_asked:
        tasks.append(Task(id="plan_nutrition#1", type="plan_nutrition", owner="nutrition",
                          depends_on=["design_program#1"], reason="fixed step 3"))
    state = {"user_id": f"fixed-{p['id']}", "profile": profile, "tasks": tasks, "current_task": "design_program#1",
             "inbox": [], "program_history": [], "nutrition_history": [],
             "chat": [ChatMsg(role="user", text=text)]}     # the agents read the user's words, as in FitPilot
    out = designer_node(state)
    state.update({k: v for k, v in out.items() if k != "trace"})
    trace += out.get("trace", [])

    nutrition = None
    if nutrition_asked:
        state["tasks"] = tg.set_status(state["tasks"], "plan_nutrition#1", "in_progress")
        state["current_task"] = "plan_nutrition#1"
        out = nutrition_node(state)
        trace += out.get("trace", [])
        nutrition = out.get("nutrition")
    return ModeResult(mode="fixed", persona=p["id"], program=state.get("program"), nutrition=nutrition,
                      status="answered", trace=trace, extra={"profile": profile.model_dump(mode="json")})
