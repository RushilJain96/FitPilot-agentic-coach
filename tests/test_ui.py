"""M5 tests: the UI helpers (pure functions) and the Streamlit app driven headless with AppTest."""
from datetime import date

import pytest

from conftest import ex, make_block
from fitpilot import ui
from fitpilot.core.state import AgentMessage, Session, Task
from fitpilot.core.trace import TraceEvent

APP = str((__import__("pathlib").Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"))


# ---------------------------------------------------------------- helpers
def test_tasks_dot_draws_status_colours_and_only_known_edges():
    tasks = [Task(id="gather#1", type="gather_requirements", owner="intake", status="done"),
             Task(id="design#1", type="design_program", owner="program_designer", depends_on=["gather#1", "gone#9"])]
    dot = ui.tasks_dot(tasks)
    assert dot.startswith("digraph tasks {") and dot.endswith("}")
    assert f'fillcolor="{ui.STATUS_COLORS["done"]}"' in dot
    assert '"gather#1" -> "design#1";' in dot
    assert "gone#9" not in dot                       # an edge to a task that no longer exists is not drawn


def test_trace_and_message_frames_filter_and_keep_columns():
    trace = [TraceEvent(agent="planner", kind="route", text="a"), TraceEvent(agent="intake", kind="llm", text="b"),
             TraceEvent(agent="planner", kind="llm", text="c")]
    assert list(ui.trace_frame(trace, agents=["planner"])["text"]) == ["a", "c"]
    assert list(ui.trace_frame(trace, kinds=["llm"])["text"]) == ["b", "c"]
    assert list(ui.trace_frame([], agents=["x"]).columns) == ["time", "agent", "kind", "text"]
    msgs = [AgentMessage(id="m1", sender="planner", recipient="nutrition", kind="info", text="hi")]
    assert ui.messages_frame(msgs).iloc[0].to_dict() == {"from": "planner", "to": "nutrition", "kind": "info",
                                                          "text": "hi", "read": False}
    assert ui.messages_frame([]).empty


def test_week_and_history_frames():
    block = make_block([Session(name="Lower", day="thu", exercises=[ex("leg_press", 3, "main")]),
                        Session(name="Upper", day="mon", exercises=[ex("dumbbell_bench_press", 3, "main"),
                                                                    ex("seated_cable_row", 2)])])
    wf = ui.week_frame(block, 1)
    assert list(wf["day"]) == ["mon", "mon", "thu"]           # sorted by weekday, not by input order
    assert wf.iloc[0]["sets x reps"] == "3 x 8-12"
    hist = ui.history_frame([block], approved=1)
    assert hist.iloc[0]["status"] == "in effect" and hist.iloc[0]["why"] == "initial plan"


def test_calendar_figure_places_bars_by_time_of_day_and_window():
    events = [{"kind": "busy", "title": "Work", "start": "2026-12-14T09:00", "end": "2026-12-14T17:00"},
              {"kind": "session", "title": "Upper A", "start": "2026-12-14T18:30", "end": "2026-12-14T19:30"},
              {"kind": "session", "title": "Later", "start": "2027-01-30T18:00", "end": "2027-01-30T19:00"}]
    fig = ui.calendar_figure(events, date(2026, 12, 14), 14)
    busy, sessions = fig.data
    assert list(busy.base) == [9.0] and list(busy.y) == [8.0]
    assert list(sessions.base) == [18.5] and list(sessions.y) == [1.0]   # the event outside the window is left out
    assert "Upper A 18:30-19:30" in sessions.hovertext[0]


def test_progress_charts_handle_empty_logs():
    for fig in (ui.e1rm_figure([]), ui.recovery_figure([]), ui.weight_figure([]), ui.adherence_figure([])):
        assert fig.layout.title.text


# ---------------------------------------------------------------- the app, headless
@pytest.fixture
def app(monkeypatch, tmp_path):
    """The real Streamlit script, with its checkpoint database in a temp folder (calendar and logs are already
    in memory thanks to conftest)."""
    import streamlit as st
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("FITPILOT_CHECKPOINT_DB", str(tmp_path / "cp.db"))
    st.cache_resource.clear()                        # the checkpointer is cached per process
    at = AppTest.from_file(APP, default_timeout=120)
    at.run()
    yield at
    st.cache_resource.clear()


def click(at, label: str) -> bool:
    for b in at.button:
        if b.label == label and not b.disabled:
            b.click().run()
            return True
    return False


def persona_until(at, stop_heading: str | None = None, rounds: int = 10) -> None:
    """Press the persona buttons until nothing is pending (or the given gate shows)."""
    for _ in range(rounds):
        assert not at.exception, [e.value for e in at.exception]
        if stop_heading and any(m.value == f"#### {stop_heading}" for m in at.markdown):
            return
        if not (click(at, "Let the persona answer") or click(at, "Let the persona decide")):
            return


def test_app_persona_reaches_an_approved_plan_and_writes_the_calendar(app):
    from fitpilot.tools.calendar import get_calendar

    app.selectbox(key="persona_id").set_value("P02").run()
    assert click(app, "Persona starts")
    persona_until(app)
    assert not app.exception
    assert "status: **approved**" in app.caption[0].value
    assert any("approved" in s.value for s in app.success)
    sessions = get_calendar().events("demo", kind="session")
    assert sessions                                       # the calendar write happened after the gate
    assert len(app.get("plotly_chart")) >= 1 and len(app.get("graphviz_chart")) == 1
    downloads = [d.proto.label for d in app.get("download_button")]
    assert any(".ics" in label for label in downloads), downloads


def test_app_calendar_gate_reject_writes_nothing(app):
    from fitpilot.tools.calendar import get_calendar

    app.selectbox(key="persona_id").set_value("P02").run()
    click(app, "Persona starts")
    persona_until(app, stop_heading="Calendar changes need your OK")
    assert click(app, "Keep my calendar out of it")
    assert not app.exception
    assert get_calendar().events("demo", kind="session") == []
    assert any("sync is **off**" in c.value for c in app.caption)


def test_app_progress_week_runs_the_analyst(app):
    app.selectbox(key="persona_id").set_value("P02").run()
    click(app, "Persona starts")
    persona_until(app)
    next(s for s in app.selectbox if s.label == "Event script").set_value("E1").run()
    assert click(app, "+1 week")
    persona_until(app)
    assert not app.exception
    assert "status: **approved**" in app.caption[0].value
    from fitpilot.progress.store import get_store
    assert get_store().sessions("demo")                   # a simulated week of training was logged
    assert len(app.get("plotly_chart")) >= 5               # 4 progress charts + the calendar


def test_app_free_text_goes_to_intake(app):
    app.chat_input[0].set_value("I want to get stronger, 3 days a week, dumbbells at home").run()
    assert not app.exception
    assert any("Intake asks" in m.value for m in app.markdown)
    assert "waiting for you" in app.caption[0].value
