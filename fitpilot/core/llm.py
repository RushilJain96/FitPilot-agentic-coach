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

import hashlib
import json
import re
import time
from collections import deque
from pathlib import Path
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
    last: tuple[int, int] = (0, 0)            # (input, output) tokens of the most recent call
    waited_seconds: float = 0.0               # time spent waiting for rate limits
    cache_hits: int = 0                       # answers replayed from the response cache

    def add(self, agent: str, msg: Any) -> None:
        self.calls += 1
        self.by_agent[agent] = self.by_agent.get(agent, 0) + 1
        meta = getattr(msg, "usage_metadata", None) or {}
        self.last = (meta.get("input_tokens", 0) or 0, meta.get("output_tokens", 0) or 0)
        self.input_tokens += self.last[0]
        self.output_tokens += self.last[1]


class LLM(Protocol):
    name: str
    usage: Usage

    def structured(self, agent: str, messages: list[BaseMessage], schema: type[BaseModel]) -> BaseModel: ...

    def with_tools(self, agent: str, messages: list[BaseMessage], tools: list) -> AIMessage: ...


class TokenWindow:
    """Sliding 60-second token budget, so we wait *before* a call that would break a tokens-per-minute
    limit instead of being rejected (free tiers: e.g. 8,000 tokens/min on Groq)."""

    def __init__(self, tokens_per_minute: int):
        self.tpm = tokens_per_minute
        self.events: deque[tuple[float, int]] = deque()

    def _used(self, now: float) -> int:
        while self.events and now - self.events[0][0] > 60:
            self.events.popleft()
        return sum(t for _, t in self.events)

    def wait_time(self, estimate: int) -> float:
        if self.tpm <= 0:
            return 0.0
        now = time.monotonic()
        used, wait = self._used(now), 0.0
        for ts, tokens in self.events:          # oldest first: wait until enough has expired
            if used + estimate <= self.tpm:
                break
            used -= tokens
            wait = 60 - (now - ts) + 0.5
        return max(wait, 0.0)

    def record(self, tokens: int) -> None:
        self.events.append((time.monotonic(), tokens))


def estimate_tokens(messages: list[BaseMessage], extra: int = 1500) -> int:
    """Rough input estimate (~3.5 chars per token) plus room for the schema/tools and the reply."""
    return int(sum(len(str(m.content)) for m in messages) / 3.5) + extra


def retry_after(exc: Exception) -> float | None:
    """Seconds to wait from a provider's 429 message; None for daily limits (not worth waiting)."""
    text = str(exc)
    if "429" not in text and "rate limit" not in text.lower():
        return None
    if re.search(r"per day|\(RPD\)|\(TPD\)", text):
        return None
    m = re.search(r"try again in (?:(\d+)m)?([\d.]+)(ms|s)", text)
    if not m:
        return 20.0
    minutes, value, unit = int(m.group(1) or 0), float(m.group(2)), m.group(3)
    return minutes * 60 + (value / 1000 if unit == "ms" else value) + 1.0


class LLMClient:
    def __init__(self, model: Any, name: str, max_calls: int, structured_kwargs: dict | None = None,
                 tokens_per_minute: int = 0):
        self.model = model
        self.name = name
        self.max_calls = max_calls
        self.structured_kwargs = structured_kwargs or {}   # provider-specific structured-output method
        self.window = TokenWindow(tokens_per_minute)
        self.usage = Usage()
        self.on_wait: Callable[[float, str], None] | None = None   # UI hook: show "waiting 12 s"

    def _check_budget(self) -> None:
        if self.usage.calls >= self.max_calls:
            raise BudgetExceeded(f"LLM call budget of {self.max_calls} for this run is used up")

    def _sleep(self, seconds: float, why: str) -> None:
        self.usage.waited_seconds += seconds
        if self.on_wait:
            self.on_wait(seconds, why)
        time.sleep(seconds)

    def _invoke(self, runnable, messages: list[BaseMessage]):
        """Call the provider within the token budget; on a per-minute 429, wait as told and retry."""
        estimate = estimate_tokens(messages)
        for attempt in range(4):
            wait = self.window.wait_time(estimate)
            if wait > 0:
                self._sleep(wait, "token budget")
            try:
                return runnable.invoke(messages)
            except Exception as exc:
                delay = retry_after(exc)
                if delay is None or attempt == 3 or delay > 90:
                    raise LLMError(f"{type(exc).__name__}: {exc}") from exc
                self._sleep(delay, "provider rate limit (429)")

    def _record(self, agent: str, msg: Any, messages: list[BaseMessage]) -> None:
        self.usage.add(agent, msg)
        used = sum(self.usage.last) or estimate_tokens(messages)
        self.window.record(used)

    def structured(self, agent, messages, schema):
        runnable = self.model.with_structured_output(schema, include_raw=True, **self.structured_kwargs)
        last_error: Exception | None = None
        for attempt in range(2):  # one retry on unparseable output
            self._check_budget()
            msgs = messages
            if attempt == 1:
                msgs = messages + [HumanMessage(
                    f"Your previous answer could not be parsed ({last_error}). "
                    "Answer again, strictly following the required schema.")]
            try:
                out = self._invoke(runnable, msgs)
            except LLMError as exc:
                # Groq checks the JSON against the schema server-side and answers 400 json_validate_failed:
                # that is an unparseable answer, so it gets the same one retry with a nudge (D55)
                if "json_validate_failed" not in str(exc) or attempt == 1:
                    raise
                self.usage.calls += 1                      # the failed call still counts against the budget
                self.usage.by_agent[agent] = self.usage.by_agent.get(agent, 0) + 1
                last_error = "the provider rejected the JSON because it did not match the schema"
                continue
            self._record(agent, out.get("raw"), msgs)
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
        msg = self._invoke(self.model.bind_tools(tools), messages)
        self._record(agent, msg, messages)
        return msg


Responder = Callable[[str, str, list[BaseMessage], Any], Any]


def check_llm_fault(agent: str) -> None:
    """FAULT_INJECT=llm (every agent) or llm_<agent> (one agent; ':N' = only the first N calls)."""
    from fitpilot.core.config import fault_injected

    if fault_injected("llm") or fault_injected(f"llm_{agent}"):
        raise LLMError(f"LLM unavailable for {agent} (injected fault)")


class ScriptedLLM:
    """Offline LLM for tests and demos without a key.

    ``responder(agent, kind, messages, schema_or_tools)`` returns either a Pydantic object
    (kind == "structured") or an AIMessage (kind == "tools"). Raise LLMError to simulate failures.
    """

    def __init__(self, responder: Responder, name: str = "scripted"):
        self.responder = responder
        self.name = name
        self.usage = Usage()
        self.check_faults = True          # the Router checks instead when it wraps this client

    def structured(self, agent, messages, schema):
        if self.check_faults:
            check_llm_fault(agent)
        self.usage.add(agent, None)
        out = self.responder(agent, "structured", messages, schema)
        if isinstance(out, dict):
            out = schema.model_validate(out)
        return out

    def with_tools(self, agent, messages, tools):
        if self.check_faults:
            check_llm_fault(agent)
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

        extra = {}
        if "gpt-oss" in model_name:  # reasoning models: hidden reasoning tokens count against free-tier limits
            extra["reasoning_effort"] = env("LLM_REASONING_EFFORT", "low")
        # max_retries=0: our own client waits the time Groq asks for (see LLMClient._invoke)
        return ChatGroq(model=model_name, temperature=temperature, max_retries=0, rate_limiter=limiter, **extra)
    raise LLMError(f"Unknown LLM_PROVIDER '{provider}' (use gemini, groq or fake)")


class ResponseCache:
    """SQLite record/replay of LLM answers, keyed by model + full prompt + schema/tools.

    Used for evaluation: the first run spends quota, re-running the same scenario replays the
    stored answers for free and makes results reproducible. Off unless LLM_CACHE is set.
    """

    def __init__(self, path: str):
        import sqlite3

        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.execute("CREATE TABLE IF NOT EXISTS cache (key TEXT PRIMARY KEY, value TEXT)")

    @staticmethod
    def key(model: str, kind: str, messages: list[BaseMessage], extra: str) -> str:
        parts = [model, kind, extra]
        for m in messages:
            parts.append(f"{m.type}:{m.content}:{json.dumps(getattr(m, 'tool_calls', None) or [], sort_keys=True)}")
        return hashlib.sha256("\n".join(parts).encode("utf-8")).hexdigest()

    def get(self, key: str) -> str | None:
        row = self.db.execute("SELECT value FROM cache WHERE key = ?", (key,)).fetchone()
        return row[0] if row else None

    def put(self, key: str, value: str) -> None:
        self.db.execute("INSERT OR REPLACE INTO cache VALUES (?, ?)", (key, value))
        self.db.commit()


class Router:
    """One LLM per agent role (e.g. Designer on a stronger model), each with its own rate limits,
    sharing one usage counter, call budget and optional response cache."""

    def __init__(self, clients: dict[str, LLM], default: LLM, cache: ResponseCache | None = None):
        self.clients, self.default, self.cache = clients, default, cache
        self.usage = Usage()
        for c in [default, *clients.values()]:
            c.usage = self.usage
            if hasattr(c, "check_faults"):
                c.check_faults = False
        names = sorted({c.name for c in [default, *clients.values()]})
        self.name = " + ".join(names) if len(names) > 1 else names[0]

    def client(self, agent: str) -> LLM:
        return self.clients.get(agent, self.default)

    @property
    def on_wait(self):
        return getattr(self.default, "on_wait", None)

    @on_wait.setter
    def on_wait(self, fn) -> None:
        for c in [self.default, *self.clients.values()]:
            if hasattr(c, "on_wait"):
                c.on_wait = fn

    def structured(self, agent, messages, schema):
        check_llm_fault(agent)
        c = self.client(agent)
        key = self.cache and ResponseCache.key(c.name, "structured", messages, json.dumps(schema.model_json_schema()))
        if key and (hit := self.cache.get(key)):
            self.usage.cache_hits += 1
            return schema.model_validate_json(hit)
        out = c.structured(agent, messages, schema)
        if key:
            self.cache.put(key, out.model_dump_json())
        return out

    def with_tools(self, agent, messages, tools):
        check_llm_fault(agent)
        c = self.client(agent)
        key = self.cache and ResponseCache.key(c.name, "tools", messages, ",".join(sorted(t.name for t in tools)))
        if key and (hit := self.cache.get(key)):
            self.usage.cache_hits += 1
            data = json.loads(hit)
            return AIMessage(content=data["content"], tool_calls=data["tool_calls"])
        msg = c.with_tools(agent, messages, tools)
        if key:
            self.cache.put(key, json.dumps({"content": msg.content if isinstance(msg.content, str) else str(msg.content),
                                            "tool_calls": msg.tool_calls or []}))
        return msg


def _make_client(spec: str) -> LLM:
    """spec = 'provider:model' (model may contain '/' or ':')."""
    provider, _, model_name = spec.partition(":")
    provider = provider.strip().lower()
    if provider == "fake":
        from fitpilot.sim.fake_llm import default_responder

        return ScriptedLLM(default_responder, name="fake")
    max_calls = int(env("LLM_MAX_CALLS_PER_RUN", "80"))
    # Groq: native JSON-schema output; forced tool calls fail on gpt-oss models (DECISIONS D26)
    structured = {"method": "json_schema"} if provider == "groq" else {}
    tpm = int(env(f"LLM_TOKENS_PER_MINUTE_{provider.upper()}", env("LLM_TOKENS_PER_MINUTE", "0")))
    return LLMClient(_build_real_model(provider, model_name.strip()), f"{provider}:{model_name.strip()}",
                     max_calls, structured, tokens_per_minute=tpm)


def parse_routes(raw: str | None) -> dict[str, str]:
    """'program_designer=groq:openai/gpt-oss-120b, nutrition=gemini:gemini-2.5-flash' -> {agent: spec}"""
    routes = {}
    for part in (raw or "").split(","):
        if "=" in part:
            agent, spec = part.split("=", 1)
            routes[agent.strip()] = spec.strip()
    return routes


_current: LLM | None = None


def get_llm() -> LLM:
    """The process-wide LLM router, built from .env on first use (see DECISIONS D30)."""
    global _current
    if _current is None:
        provider = (env("LLM_PROVIDER", "gemini") or "gemini").lower()
        default_spec = "fake:" if provider == "fake" else f"{provider}:{env('LLM_MODEL', 'gemini-2.5-flash')}"
        specs = parse_routes(env("LLM_ROUTES")) if provider != "fake" else {}
        built: dict[str, LLM] = {default_spec: _make_client(default_spec)}
        clients = {}
        for agent, spec in specs.items():
            if spec not in built:
                built[spec] = _make_client(spec)
            clients[agent] = built[spec]
        cache_path = env("LLM_CACHE")
        cache = ResponseCache(cache_path) if cache_path and provider != "fake" else None
        _current = Router(clients, built[default_spec], cache)
    return _current


def set_llm(llm: LLM | None) -> None:
    """Swap the LLM (tests inject a ScriptedLLM; None resets to the .env choice)."""
    global _current
    _current = llm
