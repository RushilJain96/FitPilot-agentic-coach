"""Drive the graph for one user (thread): start, resume after an interrupt, inspect state.

Used by the CLI, the tests and (in M5) the Streamlit app, so they all behave the same way.
"""
from __future__ import annotations

from typing import Callable

from langgraph.types import Command

from fitpilot.core.config import TRACE_DIR
from fitpilot.core.trace import TraceEvent, append_jsonl
from fitpilot.graph import build_graph

EventSink = Callable[[TraceEvent], None]


class Runner:
    def __init__(self, user_id: str, checkpointer=None, on_event: EventSink | None = None, save_trace: bool = True):
        self.user_id = user_id
        self.checkpointer = checkpointer
        self.graph = build_graph(checkpointer)
        self.config = {"configurable": {"thread_id": user_id}, "recursion_limit": 200}
        self.on_event = on_event or (lambda ev: None)
        self.trace_path = TRACE_DIR / f"{user_id}.jsonl" if save_trace else None

    # ---------------------------------------------------------------- inspection
    def snapshot(self):
        return self.graph.get_state(self.config)

    @property
    def values(self) -> dict:
        return self.snapshot().values or {}

    def pending(self) -> dict | None:
        """The interrupt payload the graph is waiting on, if any."""
        snap = self.snapshot()
        return snap.interrupts[0].value if snap.interrupts else None

    def exists(self) -> bool:
        return bool(self.values)

    def reset(self) -> None:
        if self.checkpointer is not None and hasattr(self.checkpointer, "delete_thread"):
            self.checkpointer.delete_thread(self.user_id)
        if self.trace_path and self.trace_path.exists():
            self.trace_path.unlink()

    # ---------------------------------------------------------------- running
    def send(self, text: str) -> dict | None:
        """New free-text message from the user (a goal, feedback, or a change)."""
        return self._run({"user_input": text, "user_id": self.user_id})

    def send_event(self, event: dict) -> dict | None:
        """A progress event: weekly_checkin, missed_session, travel or pain_report (see progress/simulator.py)."""
        return self._run({"event": event, "user_id": self.user_id})

    def drive_event(self, event: dict, answer_fn: Callable[[dict], object], max_turns: int = 20) -> dict | None:
        pending = self.send_event(event)
        turns = 0
        while pending is not None and turns < max_turns:
            pending = self.resume(answer_fn(pending))
            turns += 1
        return pending

    def resume(self, answer) -> dict | None:
        """Answer the pending question or approval."""
        return self._run(Command(resume=answer))

    def _run(self, inp) -> dict | None:
        # durability="exit": save one checkpoint when the run pauses (interrupt) or ends, not after every
        # node; a crash mid-run leaves the previous checkpoint intact, so a run is all-or-nothing (D46)
        for update in self.graph.stream(inp, self.config, stream_mode="updates", durability="exit"):
            for node, delta in update.items():
                if node.startswith("__") or not delta:
                    continue
                events = delta.get("trace", [])
                for ev in events:
                    self.on_event(ev)
                if self.trace_path and events:
                    append_jsonl(self.trace_path, events)
        self._prune()
        return self.pending()

    def _prune(self) -> None:
        """Older checkpoints are never read again: keep only the latest one for this user."""
        try:
            self.checkpointer.prune([self.user_id])
        except (AttributeError, NotImplementedError):
            pass

    def drive(self, first_text: str, answer_fn: Callable[[dict], object], max_turns: int = 30) -> dict | None:
        """Run to completion, answering every interrupt with ``answer_fn`` (persona mode, tests)."""
        pending = self.send(first_text)
        turns = 0
        while pending is not None and turns < max_turns:
            pending = self.resume(answer_fn(pending))
            turns += 1
        return pending
