"""M4: scheduler, mock calendar, calendar approval gate, .ics, faults and exports."""
import json
from datetime import date, datetime

import pytest

from conftest import ex, make_block
from fitpilot.agents.human import parse_time
from fitpilot.core.config import fault_injected, reset_faults
from fitpilot.core.state import PlanPatch, Session, TaskProposal
from fitpilot.planning import tasks as tg
from fitpilot.progress import adapt
from fitpilot.runner import Runner
from fitpilot.sim.persona_user import PersonaUser, load_persona
from fitpilot.tools import calendar as cal

MONDAY = date(2027, 1, 4)


def busy(*spans):
    return [(datetime.fromisoformat(f"2027-01-05T{a}"), datetime.fromisoformat(f"2027-01-05T{b}"), t)
            for a, b, t in spans]


def block2():
    return make_block([Session(name="A", day="mon", exercises=[ex("dumbbell_bench_press", 3, "main")]),
                       Session(name="B", day="thu", exercises=[ex("leg_press", 3, "main")])])


# ---------------------------------------------------------------- free slots
def test_best_slot_avoids_busy_time_and_says_why():
    b = busy(("09:00", "17:30", "Work"), ("17:45", "19:30", "Spanish class"))
    st, en, note = cal.best_slot(b, date(2027, 1, 5), 55, "18:00")
    assert st.strftime("%H:%M") == "19:30" and (en - st).seconds == 55 * 60
    assert "Spanish class" in note
    assert cal.best_slot(b, date(2027, 1, 5), 55, "19:30")[2] == ""          # preferred time free: no note


def test_full_day_is_unscheduled():
    assert cal.best_slot(busy(("05:00", "23:00", "Conference")), date(2027, 1, 5), 50, "18:00") is None


def test_proposal_is_a_diff_against_the_calendar():
    c = cal.MockCalendar(":memory:")
    block = block2()
    first = cal.propose("u", block, MONDAY.isoformat(), MONDAY, cal=c)
    assert [ch.action for ch in first.changes] == ["create"] * 8
    for ch in first.changes:
        c.add("u", ch.title, ch.start, ch.end, "session", ch.week, ch.session, 1)
    assert cal.propose("u", block, MONDAY.isoformat(), MONDAY, cal=c).changes == []       # nothing to do
    # week 2: session B moves to Saturday (the user offered it); today is Monday of week 2
    today = date(2027, 1, 11)
    moved = adapt.new_version(block, 2, "missed session", current_week=2, days_done=0)
    moved.weeks[1].sessions[1].day = "sat"
    changes = cal.propose("u", moved, MONDAY.isoformat(), today, cal=c).changes
    assert [(ch.action, ch.week, ch.session) for ch in changes] == [("move", 2, "B")]
    assert changes[0].start.startswith("2027-01-16")
    # a session dropped from the coming weeks is deleted; past events are never touched
    dropped = adapt.new_version(block, 3, "drop", current_week=2, days_done=0)
    for w in dropped.weeks[2:]:
        w.sessions = [s for s in w.sessions if s.name != "B"]
    acts = {(ch.action, ch.week) for ch in cal.propose("u", dropped, MONDAY.isoformat(), today, cal=c).changes}
    assert acts == {("delete", 3), ("delete", 4)}


# ---------------------------------------------------------------- .ics
def test_ics_round_trip_with_escaping_and_folding():
    events = [{"title": "FitPilot: Upper; A, week 1", "start": "2027-01-04T18:00", "end": "2027-01-04T18:55",
               "description": "Week 1\n- Dumbbell bench press: 3 x 8-12, RIR 2\n" + "Tempo é lento. " * 12}]
    text = cal.to_ics(events)
    assert text.startswith("BEGIN:VCALENDAR\r\n") and text.endswith("END:VCALENDAR\r\n")
    assert all(len(line.encode("utf-8")) <= 75 for line in text.split("\r\n"))
    back = cal.parse_ics(text)
    assert back[0]["SUMMARY"] == events[0]["title"]
    assert back[0]["DESCRIPTION"] == events[0]["description"]
    assert back[0]["DTSTART"] == "20270104T180000"


# ---------------------------------------------------------------- faults
def test_transient_and_persistent_faults(monkeypatch):
    monkeypatch.setenv("FAULT_INJECT", "calendar:2,exercise_search")
    reset_faults()
    assert [fault_injected("calendar") for _ in range(3)] == [True, True, False]
    assert all(fault_injected("exercise_search") for _ in range(3))
    assert not fault_injected("food_lookup")
    res = cal.calendar_tool("create", "u", title="x", start="2027-01-04T18:00", end="2027-01-04T19:00")
    assert res["ok"] is True                                   # the third call goes through
    monkeypatch.setenv("FAULT_INJECT", "calendar")
    assert cal.calendar_tool("delete", "u", event_id="nope") == {
        "ok": False, "error": "calendar service unavailable (injected fault)"}


def test_parse_time():
    assert parse_time("mornings at 7:00 please") == "07:00"
    assert parse_time("7pm") == "19:00"
    assert parse_time("evenings") == "18:00"
    assert parse_time("whenever") is None


# ---------------------------------------------------------------- invariant I7
def test_calendar_write_always_gets_a_fresh_approval():
    res = tg.apply_patch([], PlanPatch(goal_summary="", rationale="", add=[TaskProposal(type="schedule_sessions", reason="x")]))
    types = [t.type for t in res.tasks]
    assert types == ["schedule_sessions", "approve_calendar", "write_calendar"]
    tasks = [t.model_copy(update={"status": "done"}) for t in res.tasks]
    # the LLM tries to write directly: code inserts a new proposal and a new gate, never reuses the old one
    res2 = tg.apply_patch(tasks, PlanPatch(goal_summary="", rationale="", add=[TaskProposal(type="write_calendar", reason="y")]))
    new = {t.type: t for t in res2.added}
    assert set(new) == {"schedule_sessions", "approve_calendar", "write_calendar"}
    assert new["write_calendar"].depends_on == [new["approve_calendar"].id] == ["approve_calendar#2"]
    assert new["approve_calendar"].depends_on == [new["schedule_sessions"].id]


# ---------------------------------------------------------------- whole runs (offline LLM)
def onboard(pid: str, calendar_answers=None):
    data = load_persona(pid)
    if calendar_answers is not None:
        data["calendar_answers"] = calendar_answers
    persona = PersonaUser(data)
    seen = []

    def answer(p):
        seen.append(p)
        return persona.answer(p)

    runner = Runner(pid, None, save_trace=False)
    cal.seed_busy(cal.get_calendar(), pid, data.get("calendar_busy"), date.today(), 60)
    assert runner.drive(persona.opening, answer) is None
    return runner, seen


def test_approved_plan_is_scheduled_after_calendar_approval():
    runner, seen = onboard("P02")
    v = runner.values
    gates = [p for p in seen if "calendar" in p.get("topics", [])]
    assert len(gates) == 1 and "Spanish class" in gates[0]["text"]       # busy evening shown in the proposal
    events = cal.get_calendar().events("P02", kind="session")
    assert len(events) == sum(len(w.sessions) for w in v["program"].weeks)
    assert v["calendar_version"] == v["approved_version"]
    tue = [e for e in events if datetime.fromisoformat(e["start"]).weekday() == 1]
    assert tue and all(e["start"].endswith("19:30") for e in tue)


def test_rejecting_the_calendar_writes_nothing_and_turns_sync_off():
    runner, _ = onboard("P06", calendar_answers=[{"decision": "reject", "comment": ""}])
    v = runner.values
    assert v["status"] == "approved" and v["calendar_sync"] is False
    assert cal.get_calendar().events("P06", kind="session") == []
    assert any(t.type == "write_calendar" and t.status == "cancelled" for t in v["tasks"])


def test_edit_reschedules_at_the_requested_time():
    runner, seen = onboard("P06", calendar_answers=[{"decision": "edit", "comment": "mornings at 7:00"}])
    assert len([p for p in seen if "calendar" in p.get("topics", [])]) == 2
    events = cal.get_calendar().events("P06", kind="session")
    assert events and all(e["start"].endswith("07:00") for e in events)


def test_calendar_outage_exports_ics_and_keeps_the_plan(monkeypatch):
    monkeypatch.setenv("FAULT_INJECT", "calendar")
    runner, seen = onboard("P06")
    v = runner.values
    assert v["status"] == "approved" and not [p for p in seen if "calendar" in p.get("topics", [])]
    assert cal.get_calendar().events("P06", kind="session") == []
    msg = next(m.text for m in v["chat"] if m.agent == "scheduler")
    assert "sessions.ics" in msg
    errors = [e.text for e in v["trace"] if e.kind == "error"]
    assert len(errors) == 3                                            # first try + 2 retries


def test_transient_calendar_fault_recovers_by_retry(monkeypatch):
    monkeypatch.setenv("FAULT_INJECT", "calendar_write:1")
    runner, _ = onboard("P06")
    v = runner.values
    assert v["calendar_version"] == v["approved_version"]
    assert any("succeeded on attempt 2" in e.text for e in v["trace"])


def test_failing_writes_stop_after_one_change(monkeypatch):
    monkeypatch.setenv("FAULT_INJECT", "calendar_write")
    runner, _ = onboard("P06")
    v = runner.values
    errors = [e.text for e in v["trace"] if e.kind == "error"]
    assert len(errors) == 3 and v.get("calendar_version") is None       # circuit breaker: no hammering
    assert any("saved as" in m.text for m in v["chat"] if m.agent == "scheduler")


def test_planner_outage_still_applies_user_edits(monkeypatch):
    monkeypatch.setenv("FAULT_INJECT", "llm_planner")
    runner, _ = onboard("P02")                     # P02 asks for arm work before approving
    v = runner.values
    assert v["approved_version"] == 2
    assert any("planner LLM failed" in e.text for e in v["trace"])


def test_exports_write_markdown_json_and_ics():
    from fitpilot import exports

    runner, _ = onboard("P09")
    paths = exports.export_all("P09", runner.values)
    md = paths["markdown"].read_text(encoding="utf-8")
    assert "## Training plan v" in md and "## Nutrition v" in md and "## Sources" in md and "not medical advice" in md
    data = json.loads(paths["json"].read_text(encoding="utf-8"))
    assert data["program"]["version"] == runner.values["approved_version"]
    ics = cal.parse_ics(paths["ics"].read_text(encoding="utf-8"))
    assert len(ics) == len(cal.get_calendar().events("P09", kind="session"))
    assert "RIR" in ics[0]["DESCRIPTION"]


@pytest.mark.parametrize("fault", ["calendar", "llm_progress_analyst", "retrieve_knowledge"])
def test_simulation_survives_faults(monkeypatch, fault):
    from fitpilot.graph import memory_checkpointer
    from fitpilot.progress.simulate import run_simulation

    monkeypatch.setenv("FAULT_INJECT", fault)
    res = run_simulation("P02", "E1", weeks=4, checkpointer=memory_checkpointer(), save_trace=False)
    assert res.values["status"] == "approved" and res.days == 28


def test_simulation_keeps_the_calendar_in_step():
    from fitpilot.graph import memory_checkpointer
    from fitpilot.progress.simulate import run_simulation

    res = run_simulation("P02", "E1", weeks=2, checkpointer=memory_checkpointer(), save_trace=False)
    events = cal.get_calendar().events(res.user_id, kind="session")
    upper_a_w2 = next(e for e in events if e["week"] == 2 and e["session"] == "Upper A")
    assert upper_a_w2["start"].startswith("2027-01-16")                 # the missed Monday, moved to Saturday
    assert res.values["calendar_version"] == res.values["approved_version"]
