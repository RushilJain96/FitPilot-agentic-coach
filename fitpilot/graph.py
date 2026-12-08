"""LangGraph wiring: a supervisor (Planner) with specialist nodes that always return to it.

    START -> planner -> {intake | program_designer | nutrition | safety_reviewer | progress_analyst | scheduler
                         | human | END}
    every specialist -> planner

The order in which specialists run is NOT encoded in edges: it comes from the task graph the
Planner maintains in the state. Edges only say "go back to the planner".
"""
from __future__ import annotations

import os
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


class CompactSqliteSaver(SqliteSaver):
    """SQLite checkpointer that keeps only each user's latest checkpoint (DECISIONS D46).

    FitPilot never rewinds to an older checkpoint; it only resumes the latest one. LangGraph's
    SqliteSaver leaves ``prune`` unimplemented because of DeltaChannel state; our state has no
    DeltaChannel (every channel stores its full value; tested), so dropping older checkpoints and
    their writes is safe. Freed pages go back to the file system (incremental auto-vacuum).
    """

    def prune(self, thread_ids, *, strategy: str = "keep_latest") -> None:
        with self.cursor() as cur:
            for tid in map(str, thread_ids):
                if strategy == "delete":
                    cur.execute("DELETE FROM checkpoints WHERE thread_id = ?", (tid,))
                    cur.execute("DELETE FROM writes WHERE thread_id = ?", (tid,))
                    continue
                row = cur.execute("SELECT checkpoint_id FROM checkpoints WHERE thread_id = ? AND checkpoint_ns = '' "
                                  "ORDER BY checkpoint_id DESC LIMIT 1", (tid,)).fetchone()
                if row is None:
                    continue
                cur.execute("DELETE FROM checkpoints WHERE thread_id = ? AND checkpoint_id <> ?", (tid, row[0]))
                cur.execute("DELETE FROM writes WHERE thread_id = ? AND checkpoint_id <> ?", (tid, row[0]))
        self._release_pages()

    def delete_thread(self, thread_id: str) -> None:
        super().delete_thread(thread_id)
        self._release_pages()

    def _release_pages(self) -> None:
        with self.lock:
            self.conn.execute("PRAGMA incremental_vacuum")
            self.conn.commit()


def sqlite_checkpointer(path: Path | None = None) -> CompactSqliteSaver:
    path = Path(path or os.getenv("FITPILOT_CHECKPOINT_DB") or DATA_DIR / "checkpoints.db")
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), check_same_thread=False)
    conn.execute("PRAGMA auto_vacuum = INCREMENTAL")     # takes effect for a new file; `fitpilot compact` converts old ones
    return CompactSqliteSaver(conn, serde=serializer())


def compact_checkpoints(path: Path | None = None) -> tuple[int, int]:
    """Keep each user's latest checkpoint, then rebuild the file (VACUUM). Returns (bytes before, after)."""
    path = path or DATA_DIR / "checkpoints.db"
    if not path.exists():
        return 0, 0
    files = lambda: sum(p.stat().st_size for p in path.parent.glob(path.name + "*"))  # noqa: E731
    before = files()
    saver = sqlite_checkpointer(path)
    with saver.cursor() as cur:
        threads = [r[0] for r in cur.execute("SELECT DISTINCT thread_id FROM checkpoints")]
    saver.prune(threads)
    with saver.lock:
        saver.conn.execute("PRAGMA auto_vacuum = INCREMENTAL")
        saver.conn.execute("VACUUM")
        saver.conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    saver.conn.close()
    return before, files()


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
