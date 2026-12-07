"""LLM access for every agent.

Agents never talk to a provider SDK directly. They call two methods:

* ``structured(agent, messages, schema)``  -> a validated Pydantic object
* ``with_tools(agent, messages, tools)``    -> an AIMessage that may contain tool calls

Two implementations share that interface:

* ``LLMClient``   wraps a real LangChain chat model (Gemini or Groq free tier), adding a
  client-side rate limiter, one retry on unparseable output, and a per-run call budget.
* ``ScriptedLLM`` returns canned answers from a Python function. All graph tests use it,
  so tests are deterministic and never spend free-tier quota.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Protocol

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from pydantic import BaseModel, ValidationError

from fitpilot.core.config import env, settings


class LLMError(RuntimeError):
    """The model failed (network, quota, unparseable output). Agents catch this and fall back."""


class BudgetExceeded(LLMError):
    """The per-run call budget is used up (protects the free-tier daily quota)."""


@dataclass
class Usage:
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    by_agent: dict[str, int] = field(default_factory=dict)

    def add(self, agent: str, msg: Any) -> None:
        self.calls += 1
        self.by_agent[agent] = self.by_agent.get(agent, 0) + 1
        meta = getattr(msg, "usage_metadata", None) or {}
        self.input_tokens += meta.get("input_tokens", 0) or 0
        self.output_tokens += meta.get("output_tokens", 0) or 0


class LLM(Protocol):
    name: str
    usage: Usage

    def structured(self, agent: str, messages: list[BaseMessage], schema: type[BaseModel]) -> BaseModel: ...

    def with_tools(self, agent: str, messages: list[BaseMessage], tools: list) -> AIMessage: ...


class LLMClient:
    def __init__(self, model: Any, name: str, max_calls: int):
        self.model = model
        self.name = name
        self.max_calls = max_calls
        self.usage = Usage()

    def _check_budget(self) -> None:
        if self.usage.calls >= self.max_calls:
            raise BudgetExceeded(f"LLM call budget of {self.max_calls} for this run is used up")

    def structured(self, agent, messages, schema):
        runnable = self.model.with_structured_output(schema, include_raw=True)
        last_error: Exception | None = None
        for attempt in range(2):  # one retry on unparseable output
            self._check_budget()
            msgs = messages
            if attempt == 1:
                msgs = messages + [HumanMessage(
                    f"Your previous answer could not be parsed ({last_error}). "
                    "Answer again, strictly following the required schema.")]
            try:
                out = runnable.invoke(msgs)
            except Exception as exc:  # network, quota, provider errors
                raise LLMError(f"{type(exc).__name__}: {exc}") from exc
            self.usage.add(agent, out.get("raw"))
            parsed = out.get("parsed")
            if isinstance(parsed, schema):
                return parsed
            if isinstance(parsed, dict):
                try:
                    return schema.model_validate(parsed)
                except ValidationError as exc:
                    last_error = exc
                    continue
            last_error = out.get("parsing_error") or "no structured output returned"
        raise LLMError(f"structured output failed twice: {last_error}")

    def with_tools(self, agent, messages, tools):
        self._check_budget()
        try:
            msg = self.model.bind_tools(tools).invoke(messages)
        except Exception as exc:
            raise LLMError(f"{type(exc).__name__}: {exc}") from exc
        self.usage.add(agent, msg)
        return msg


Responder = Callable[[str, str, list[BaseMessage], Any], Any]


class ScriptedLLM:
    """Offline LLM for tests and demos without a key.

    ``responder(agent, kind, messages, schema_or_tools)`` returns either a Pydantic object
    (kind == "structured") or an AIMessage (kind == "tools"). Raise LLMError to simulate failures.
    """

    def __init__(self, responder: Responder, name: str = "scripted"):
        self.responder = responder
        self.name = name
        self.usage = Usage()

    def structured(self, agent, messages, schema):
        self.usage.add(agent, None)
        out = self.responder(agent, "structured", messages, schema)
        if isinstance(out, dict):
            out = schema.model_validate(out)
        return out

    def with_tools(self, agent, messages, tools):
        self.usage.add(agent, None)
        return self.responder(agent, "tools", messages, tools)


def _build_real_model(provider: str, model_name: str):
    from langchain_core.rate_limiters import InMemoryRateLimiter

    rpm = float(env("LLM_REQUESTS_PER_MINUTE", "10"))
    limiter = InMemoryRateLimiter(requests_per_second=rpm / 60.0, check_every_n_seconds=0.1, max_bucket_size=1)
    temperature = settings()["llm"]["temperature"]
    if provider == "gemini":
        if not env("GOOGLE_API_KEY"):
            raise LLMError("GOOGLE_API_KEY is not set. Copy .env.example to .env and add your key.")
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(model=model_name, temperature=temperature, max_retries=3,
                                      rate_limiter=limiter)
    if provider == "groq":
        if not env("GROQ_API_KEY"):
            raise LLMError("GROQ_API_KEY is not set. Copy .env.example to .env and add your key.")
        from langchain_groq import ChatGroq

        return ChatGroq(model=model_name, temperature=temperature, max_retries=3, rate_limiter=limiter)
    raise LLMError(f"Unknown LLM_PROVIDER '{provider}' (use gemini, groq or fake)")


_current: LLM | None = None


def get_llm() -> LLM:
    """The process-wide LLM, built from .env on first use."""
    global _current
    if _current is None:
        provider = (env("LLM_PROVIDER", "gemini") or "gemini").lower()
        if provider == "fake":
            from fitpilot.sim.fake_llm import default_responder

            _current = ScriptedLLM(default_responder, name="fake")
        else:
            model_name = env("LLM_MODEL", "gemini-2.5-flash")
            max_calls = int(env("LLM_MAX_CALLS_PER_RUN", "80"))
            _current = LLMClient(_build_real_model(provider, model_name), f"{provider}:{model_name}", max_calls)
    return _current


def set_llm(llm: LLM | None) -> None:
    """Swap the LLM (tests inject a ScriptedLLM; None resets to the .env choice)."""
    global _current
    _current = llm
