"""Shared agent machinery.

``run_tool_loop`` is a small ReAct-style loop: the LLM sees its tools, decides whether to call
any (possibly several at once), sees the results, and repeats for at most N rounds. Then it
must return its final answer as a validated Pydantic object. The loop is ours (not a prebuilt
agent) so every tool call lands in the trace and failures are handled explicitly.
"""
from __future__ import annotations

import json
import uuid
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from pydantic import BaseModel

from fitpilot.core.config import prompt, settings
from fitpilot.core.llm import LLM, LLMError
from fitpilot.core.state import AgentMessage, FitState
from fitpilot.core.trace import Tracer, short


def run_tool_loop(llm: LLM, agent: str, system: str, user: str, tools: list, schema: type[BaseModel],
                  tracer: Tracer, max_rounds: int | None = None) -> BaseModel:
    max_rounds = max_rounds or settings()["llm"]["max_tool_iterations"]
    by_name = {t.name: t for t in tools}
    messages: list = [SystemMessage(system), HumanMessage(user)]
    observations: list[str] = []
    for round_no in range(1, max_rounds + 1):
        try:
            ai = llm.with_tools(agent, messages, tools)
        except LLMError as exc:
            if "tool call validation failed" not in str(exc).lower() and "tool_use_failed" not in str(exc):
                raise
            # the provider rejected malformed tool arguments: tell the model and let it try again
            tracer("error", f"round {round_no}: malformed tool call rejected by the provider; asking the model to fix it")
            messages.append(HumanMessage(f"Your last tool call was rejected: {short(str(exc), 400)}. "
                                         "Check the tool's argument schema and try again, or answer if you are done."))
            continue
        messages.append(ai)
        calls = getattr(ai, "tool_calls", None) or []
        tok = f" [tokens in={llm.usage.last[0]} out={llm.usage.last[1]}]"
        tracer("llm", (f"round {round_no}: {len(calls)} tool call(s)" if calls else
                       f"round {round_no}: finished using tools") + tok)
        if not calls:
            break
        for call in calls:
            tool = by_name.get(call["name"])
            if tool is None:
                result: dict[str, Any] = {"ok": False, "error": f"unknown tool {call['name']}"}
            else:
                try:
                    result = tool.invoke(call["args"])
                except Exception as exc:  # tools should not raise; guard anyway
                    result = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
            tracer.tool(call["name"], call["args"], result)
            content = json.dumps(result, default=str)
            # compact log for the final call: search args are short; calculator args echo whole sessions
            args = call["args"] if call["name"] != "training_calculator" else {"op": call["args"].get("op")}
            observations.append(f"{call['name']}({json.dumps(args, default=str)}) -> {content}")
            messages.append(ToolMessage(content=content, tool_call_id=call.get("id") or str(uuid.uuid4())))
    # Final answer: a fresh call with the task plus a compact log of tool results, instead of replaying
    # the tool-call history (some providers reject that once tools are unbound; also fewer tokens).
    final_user = (user + "\n\nTOOL RESULTS YOU GATHERED:\n" + ("\n".join(observations) or "(none)") +
                  "\n\nNow return your final answer in the required structured format. "
                  "Use only ids (exercises, foods, sources) that appeared in the tool results.")
    return llm.structured(agent, [SystemMessage(system), HumanMessage(final_user)], schema)


def structured_call(llm: LLM, agent: str, system: str, user: str, schema: type[BaseModel]) -> BaseModel:
    return llm.structured(agent, [SystemMessage(system), HumanMessage(user)], schema)


def system_prompt(agent: str) -> str:
    return prompt("common") + "\n\n" + prompt(agent)


def new_msg(sender: str, recipient: str, kind: str, text: str = "", payload: dict | None = None) -> AgentMessage:
    return AgentMessage(id=uuid.uuid4().hex[:8], sender=sender, recipient=recipient, kind=kind, text=text,
                        payload=payload)


def unread(state: FitState, recipient: str, kinds: set[str] | None = None) -> list[AgentMessage]:
    return [m for m in state.get("inbox", []) if m.recipient == recipient and not m.consumed
            and (kinds is None or m.kind in kinds)]


def mark_read(inbox: list[AgentMessage], ids: set[str]) -> list[AgentMessage]:
    return [m.model_copy(update={"consumed": True}) if m.id in ids else m for m in inbox]


def trace_message(tracer: Tracer, msg: AgentMessage) -> None:
    tracer("message", f"{msg.sender} -> {msg.recipient} [{msg.kind}] {short(msg.text, 140)}",
           {"id": msg.id, "payload": msg.payload})
