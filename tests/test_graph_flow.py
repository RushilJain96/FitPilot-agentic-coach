"""End-to-end runs of the LangGraph agent loop on the scripted LLM (no API calls)."""
from langchain_core.messages import AIMessage

from fitpilot.core.llm import LLMError, ScriptedLLM, set_llm
from fitpilot.graph import sqlite_checkpointer
from fitpilot.runner import Runner
from fitpilot.safety import rules
from fitpilot.sim.fake_llm import default_responder
from fitpilot.sim.persona_user import PersonaUser, load_persona


def run_persona(pid: str, user_id: str | None = None, checkpointer=None) -> Runner:
    persona = PersonaUser(load_persona(pid))
    runner = Runner(user_id or pid, checkpointer, save_trace=False)
    assert runner.drive(persona.opening, persona.answer) is None
    return runner


def trace_texts(values, agent=None, kind=None):
    return [e.text for e in values["trace"] if (agent is None or e.agent == agent) and (kind is None or e.kind == kind)]


def test_vague_request_asks_follow_ups_before_planning():
    """S1: 'I want to get fit' -> Intake asks for days, minutes, equipment, experience... no plan yet."""
    runner = Runner("s1", save_trace=False)
    pending = runner.send("I want to get fit")
    assert pending["kind"] == "question"
    for field in ("days_per_week", "session_minutes", "equipment", "experience"):
        assert field in pending["fields"]
    assert runner.values.get("program") is None


def test_conflict_is_surfaced_and_resolved():
    """S2: 5 sessions requested, 3 free days -> asked once, plan has 3 sessions on free days."""
    runner = run_persona("P06")
    v = runner.values
    assert any("days_vs_availability" in t for t in trace_texts(v, "intake", "decision"))
    assert v["profile"].days_per_week == 3
    assert {s.day for s in v["program"].sessions} <= {"mon", "wed", "fri"}
    assert v["status"] == "approved"


def test_review_loop_sends_flawed_plan_back(monkeypatch):
    monkeypatch.setenv("FITPILOT_DEMO_FLAW", "overlong_session")
    runner = run_persona("P01")
    v = runner.values
    assert any(t.type == "revise_program" for t in v["tasks"])
    assert any("revise_request" in t for t in trace_texts(v, "safety_reviewer", "message"))
    assert v["approved_version"] == 2
    assert rules.check_program(v["program"], v["profile"]) == []


def test_injured_users_get_no_contraindicated_exercises():
    for pid in ("P02", "P07"):
        v = run_persona(pid).values
        assert v["status"] == "approved"
        assert rules.r4_contraindication(v["program"], v["profile"]) == []


def test_edit_triggers_replan_review_and_new_approval():
    v = run_persona("P02").values          # persona edits once, then approves
    approvals = [t for t in v["tasks"] if t.type == "approve_plan"]
    assert len(approvals) == 2 and v["approved_version"] == v["program"].version >= 2
    assert any("user_feedback" in t for t in trace_texts(v, "planner", "message"))


def test_readiness_flag_refers_without_plan():
    v = run_persona("P10").values
    assert v["status"] == "referred"
    assert v.get("program") is None
    assert v["review"].verdict == "refer"


def test_designer_llm_failure_falls_back_to_code(offline_llm):
    def responder(agent, kind, messages, schema_or_tools):
        if agent == "program_designer":
            raise LLMError("quota exceeded")
        return default_responder(agent, kind, messages, schema_or_tools)

    set_llm(ScriptedLLM(responder))
    v = run_persona("P01").values
    assert v["status"] == "approved" and v["program"].degraded
    assert any("fallback" in t for t in trace_texts(v, "program_designer", "error"))


def test_hallucinated_exercise_is_caught_by_r13(offline_llm):
    """If the LLM invents an exercise, R13 rejects the draft and the revision fixes it."""
    calls = {"n": 0}

    def responder(agent, kind, messages, schema_or_tools):
        out = default_responder(agent, kind, messages, schema_or_tools)
        if agent == "program_designer" and kind == "structured" and calls["n"] == 0:
            calls["n"] += 1
            out.sessions[0].exercises[0].exercise_id = "turbo_squat_9000"
        return out

    set_llm(ScriptedLLM(responder))
    v = run_persona("P01").values
    assert any("R13" in t for t in trace_texts(v, "safety_reviewer", "decision"))
    assert v["approved_version"] == 2


def test_resume_from_sqlite_checkpoint(tmp_path):
    """Stop at a gate, rebuild everything from disk, continue where we left off."""
    persona = PersonaUser(load_persona("P01"))
    first = Runner("resume", sqlite_checkpointer(tmp_path / "cp.db"), save_trace=False)
    pending = first.send(persona.opening)
    assert pending["kind"] == "question"
    second = Runner("resume", sqlite_checkpointer(tmp_path / "cp.db"), save_trace=False)  # "process restarted"
    assert second.pending() == pending
    while pending is not None:
        pending = second.resume(persona.answer(pending))
    assert second.values["status"] == "approved"


def test_feedback_after_approval_replans():
    runner = run_persona("P01")
    pending = runner.send("Can you swap something in, I find the plan a bit boring")
    assert pending["kind"] == "approval"
    assert runner.values["program"].version == 2
