import pytest

from fitpilot.core.llm import ScriptedLLM, set_llm
from fitpilot.core.state import PlannedExercise, Session, TrainingBlock, UserProfile
from fitpilot.sim.fake_llm import default_responder


@pytest.fixture(autouse=True)
def offline_llm(monkeypatch):
    """Every test runs on the scripted LLM: deterministic and no API quota."""
    monkeypatch.setenv("LLM_PROVIDER", "fake")
    monkeypatch.setenv("RAG_BACKEND", "bm25")   # no embedding model needed in tests
    monkeypatch.delenv("FAULT_INJECT", raising=False)
    monkeypatch.delenv("FITPILOT_DEMO_FLAW", raising=False)
    llm = ScriptedLLM(default_responder)
    set_llm(llm)
    yield llm
    set_llm(None)


@pytest.fixture(autouse=True)
def isolated_side_effects(monkeypatch, tmp_path):
    """No test touches data/ or exports/: in-memory calendar and log store, exports to a temp folder."""
    from fitpilot import exports
    from fitpilot.core import clock
    from fitpilot.core.config import reset_faults
    from fitpilot.progress.store import LogStore, set_store
    from fitpilot.tools.calendar import MockCalendar, set_calendar

    set_calendar(MockCalendar(":memory:"))
    set_store(LogStore(":memory:"))
    monkeypatch.setattr(exports, "EXPORT_DIR", tmp_path / "exports")
    reset_faults()
    yield
    set_calendar(None)
    set_store(None)
    clock.set_today(None)
    reset_faults()


@pytest.fixture
def profile() -> UserProfile:
    return UserProfile(age=30, goal="muscle_gain", experience="beginner", days_per_week=3,
                       available_days=["mon", "wed", "fri"], session_minutes=60,
                       equipment=["dumbbell", "bench", "machine", "cable"], injuries=[], medical_conditions=[],
                       readiness_flags=[])


def make_block(sessions: list[Session], limit: int | None = 60) -> TrainingBlock:
    from fitpilot.agents.designer import expand_weeks

    from fitpilot.core.state import PROGRAM_DECISIONS
    from fitpilot.tools.knowledge import fallback_citations, retrieved_ids

    log: list[dict] = []
    cites = fallback_citations(PROGRAM_DECISIONS, log)     # a correctly cited block, so only the rule under test fires
    return TrainingBlock(version=1, split_id="test", rationale="", sessions=sessions,
                         weeks=expand_weeks(sessions, limit), citations=cites, retrieved_ids=retrieved_ids(log))


def ex(eid: str, sets: int = 3, role: str = "accessory") -> PlannedExercise:
    return PlannedExercise(exercise_id=eid, sets=sets, role=role, rep_low=8, rep_high=12, rir=2)
