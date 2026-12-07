"""Free-tier robustness: token budget, 429 handling, malformed tool calls, failure chains."""
from langchain_core.messages import AIMessage

from fitpilot.agents.base import run_tool_loop
from fitpilot.core.llm import LLMError, ScriptedLLM, TokenWindow, retry_after, set_llm
from fitpilot.core.state import PlanPatch, Task
from fitpilot.core.trace import Tracer
from fitpilot.planning import tasks as tg
from fitpilot.runner import Runner
from fitpilot.sim.fake_llm import default_responder


def test_token_window_waits_only_when_budget_exceeded():
    w = TokenWindow(8000)
    assert w.wait_time(3000) == 0
    w.record(6000)
    assert w.wait_time(1000) == 0
    assert 55 < w.wait_time(3000) <= 60.5      # must wait for the 6000 to leave the window
    assert TokenWindow(0).wait_time(10**6) == 0  # disabled


def test_retry_after_parses_provider_message():
    per_minute = Exception("Error code: 429 - Rate limit reached ... tokens per minute (TPM): Limit 8000. "
                           "Please try again in 11.25s.")
    assert 12 <= retry_after(per_minute) <= 12.5
    assert retry_after(Exception("429 ... Please try again in 1m3s")) == 64.0
    assert retry_after(Exception("429 rate limit on requests per day (RPD)")) is None
    assert retry_after(Exception("400 bad request")) is None


def test_malformed_tool_call_is_fed_back_not_fatal():
    calls = {"tools": 0}

    def responder(agent, kind, messages, schema_or_tools):
        if kind == "tools":
            calls["tools"] += 1
            if calls["tools"] == 1:
                raise LLMError("BadRequestError: 400 Tool call validation failed: missing 'op'")
            return AIMessage(content="done")
        return PlanPatch(goal_summary="g", rationale="r")

    T = Tracer("test")
    out = run_tool_loop(ScriptedLLM(responder), "test", "sys", "user", [], PlanPatch, T)
    assert isinstance(out, PlanPatch) and calls["tools"] == 2
    assert any(e.kind == "error" and "malformed" in e.text for e in T.events)


def test_failed_task_cancels_whole_dependency_chain():
    tasks = [Task(id="g", type="gather_requirements", owner="intake", status="failed"),
             Task(id="s", type="screen_readiness", owner="safety_reviewer", depends_on=["g"]),
             Task(id="d", type="design_program", owner="program_designer", depends_on=["s"]),
             Task(id="r", type="review_plan", owner="safety_reviewer", depends_on=["d"])]
    while blocked := tg.blocked(tasks):
        for t in blocked:
            tasks = tg.set_status(tasks, t.id, "cancelled")
    assert [t.status for t in tasks] == ["failed", "cancelled", "cancelled", "cancelled"]


def test_intake_gives_up_cleanly_when_llm_is_down():
    def responder(agent, kind, messages, schema_or_tools):
        if agent == "intake":
            raise LLMError("RateLimitError: 429 requests per day (RPD)")
        return default_responder(agent, kind, messages, schema_or_tools)

    set_llm(ScriptedLLM(responder))
    runner = Runner("down", save_trace=False)
    pending = runner.send("I want to get fit")
    assert "couldn't process" in pending["text"]
    pending = runner.resume("3 days a week")
    pending = runner.resume("3 days a week")
    v = runner.values
    assert pending is None and v["status"] == "failed"
    assert all(t.status in {"failed", "cancelled"} for t in v["tasks"])


def test_router_sends_each_agent_to_its_model_and_cache_replays(tmp_path):
    from fitpilot.core.llm import ResponseCache, Router, parse_routes

    seen = []

    def make(name):
        def responder(agent, kind, messages, schema_or_tools):
            seen.append((name, agent))
            return PlanPatch(goal_summary=name, rationale="r")
        return ScriptedLLM(responder, name=name)

    assert parse_routes("program_designer=groq:openai/gpt-oss-120b, nutrition=gemini:x") == {
        "program_designer": "groq:openai/gpt-oss-120b", "nutrition": "gemini:x"}
    big, small = make("big"), make("small")
    router = Router({"program_designer": big}, small, ResponseCache(str(tmp_path / "c.db")))
    from langchain_core.messages import HumanMessage
    msgs = [HumanMessage("plan please")]
    assert router.structured("program_designer", msgs, PlanPatch).goal_summary == "big"
    assert router.structured("planner", msgs, PlanPatch).goal_summary == "small"
    assert router.structured("planner", msgs, PlanPatch).goal_summary == "small"   # replayed
    assert seen == [("big", "program_designer"), ("small", "planner")]
    assert router.usage.calls == 2 and router.usage.cache_hits == 1
