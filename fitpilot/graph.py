"""LangGraph wiring: a supervisor (Planner) with specialist nodes that always return to it.

    START -> planner -> {intake | program_designer | nutrition | safety_reviewer | progress_analyst | scheduler
                         | human | END}
    every specialist -> planner

The order in which specialists run is NOT encoded in edges: it comes from the task graph the
Planner maintains in the state. Edges only say "go back to the planner".
"""
from __future__ import annotations

import sqlite3
from pathlib import Path

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph

from fitpilot.agents.analyst import analyst_node
from fitpilot.agents.designer import designer_node
from fitpilot.agents.human import human_node
from fitpilot.agents.intake import intake_node
from fitpilot.agents.nutrition import nutrition_node
from fitpilot.agents.planner import planner_node
from fitpilot.agents.reviewer import reviewer_node
from fitpilot.agents.scheduler import scheduler_node
from fitpilot.core.config import DATA_DIR
from fitpilot.core.state import STATE_CLASSES, FitState

NODES = {"intake": intake_node, "program_designer": designer_node, "nutrition": nutrition_node,
         "safety_reviewer": reviewer_node, "progress_analyst": analyst_node, "scheduler": scheduler_node,
         "human": human_node}


def serializer() -> JsonPlusSerializer:
    """Checkpoint serialiser that may only rebuild our own state classes (DECISIONS D19)."""
    return JsonPlusSerializer(allowed_msgpack_modules=[(c.__module__, c.__name__) for c in STATE_CLASSES])


def sqlite_checkpointer(path: Path | None = None) -> SqliteSaver:
    path = path or DATA_DIR / "checkpoints.db"
    path.parent.mkdir(parents=True, exist_ok=True)
    return SqliteSaver(sqlite3.connect(str(path), check_same_thread=False), serde=serializer())


def memory_checkpointer() -> InMemorySaver:
    return InMemorySaver(serde=serializer())


def route(state: FitState) -> str:
    nxt = state.get("next", "end")
    return END if nxt == "end" else nxt


def build_graph(checkpointer=None):
    g = StateGraph(FitState)
    g.add_node("planner", planner_node)
    for name, fn in NODES.items():
        g.add_node(name, fn)
        g.add_edge(name, "planner")
    g.add_edge(START, "planner")
    g.add_conditional_edges("planner", route, {**{n: n for n in NODES}, END: END})
    return g.compile(checkpointer=checkpointer or memory_checkpointer())
