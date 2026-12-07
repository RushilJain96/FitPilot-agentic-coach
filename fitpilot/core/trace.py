"""Execution trace: every routing decision, tool call, message, LLM call and human decision.

Nodes collect events with a ``Tracer`` and return them under the ``trace`` key; the state
reducer appends them, so the trace is complete and ordered. The CLI and UI render it live.
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

TraceKind = Literal["plan", "route", "tool", "llm", "message", "decision", "human", "validator", "error", "info"]


class TraceEvent(BaseModel):
    ts: str = Field(default_factory=lambda: datetime.now().strftime("%H:%M:%S"))
    agent: str
    kind: TraceKind
    text: str
    data: dict[str, Any] | None = None


def short(value: Any, limit: int = 160) -> str:
    text = value if isinstance(value, str) else json.dumps(value, default=str, ensure_ascii=False)
    return text if len(text) <= limit else text[: limit - 3] + "..."


class Tracer:
    def __init__(self, agent: str):
        self.agent = agent
        self.events: list[TraceEvent] = []

    def __call__(self, kind: TraceKind, text: str, data: dict | None = None) -> None:
        self.events.append(TraceEvent(agent=self.agent, kind=kind, text=text, data=data))

    def tool(self, name: str, args: Any, result: dict) -> None:
        status = "ok" if result.get("ok") else f"FAILED: {result.get('error')}"
        self("tool", f"{name}({short(args, 120)}) -> {status}", {"tool": name, "args": args,
                                                                "summary": short(result, 300)})


def append_jsonl(path: Path, events: list[TraceEvent]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        for ev in events:
            fh.write(ev.model_dump_json() + "\n")
