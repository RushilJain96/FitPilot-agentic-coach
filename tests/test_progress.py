"""M3: progress analytics, adaptation policy, code adaptations, R10 and full simulated weeks."""
from datetime import date, timedelta

import pytest

from conftest import ex, make_block
from fitpilot.core import clock
from fitpilot.core.state import Adaptation, Injury, Session, Signal, UserProfile
from fitpilot.progress import adapt, analytics, policy
from fitpilot.progress.store import LogStore, set_store
from fitpilot.safety import rules


@pytest.fixture(autouse=True)
def reset_globals():
    yield
    clock.set_today(None)
    set_store(None)


@pytest.fixture
def lifter() -> UserProfile:
    return UserProfile(age=35, sex="male", weight_kg=80, goal="muscle_gain", experience="intermediate",
                       days_per_week=2, available_days=["mon", "thu"], session_minutes=60,
                       equipment=["dumbbell", "bench", "machine", "cable", "bands"], injuries=[],
                       medical_conditions=[], readiness_flags=[])


@pytest.fixture
def block():
    return make_block([
        Session(name="Upper", day="mon", exercises=[ex("dumbbell_bench_press", 3, "main"),
                                                    ex("chest_supported_row", 3, "main"),
                                                    ex("seated_cable_row", 2)]),
        Session(name="Lower", day="thu", exercises=[ex("leg_press", 3, "main"), ex("dumbbell_step_up", 2),
                                                    ex("dumbbell_hip_thrust", 2)]),
    ])


# ---------------------------------------------------------------- analytics
def test_e1rm_uses_reps_plus_rir():
    assert analytics.e1rm(100, 5, 0) == pytest.approx(116.7, abs=0.1)
    assert analytics.e1rm(100, 3, 2) == analytics.e1rm(100, 5, 0)


def test_adherence_counts_made_up_sessions():
    rows = [{"week": 1, "session": "A", "status": "done"}, {"week": 1, "session": "B", "status": "missed"},
            {"week": 2, "session": "A", "status": "missed"}, {"week": 2, "session": "A", "status": "done"},
            {"week": 2, "session": "B", "status": "done"}]
    assert analytics.adherence(rows) == {1: 0.5, 2: 1.0}


def test_plateau_rules():
    trend = {"dumbbell_bench_press": {1: 60.0, 2: 59.0}, "leg_press": {1: 150.0, 2: 156.0}}
    flagged = analytics.plateaus(trend, 2)
    assert [s.target for s in flagged] == ["dumbbell_bench_press"]
    assert analytics.plateaus({"dumbbell_bench_press": {1: 60.0}}, 1) == []          # one week is not a trend
    assert analytics.plateaus(trend, 2, skip_weeks={2}) == []                         # deload/travel week
    # a lighter (deload) week in between is ignored, not compared
    assert analytics.plateaus({"leg_press": {1: 150.0, 2: 120.0, 3: 155.0}}, 3, skip_weeks={2}) == []


def test_only_loaded_main_lifts_are_tracked():
    sets = [{"exercise_id": "push_up", "role": "main", "week": 1, "weight_kg": 80, "reps": 10, "rir": 2},
            {"exercise_id": "dumbbell_bench_press", "role": "main", "week": 1, "weight_kg": 30, "reps": 8, "rir": 2},
            {"exercise_id": "seated_cable_row", "role": "accessory", "week": 1, "weight_kg": 40, "reps": 10, "rir": 2}]
    assert set(analytics.e1rm_by_week(sets)) == {"dumbbell_bench_press"}


def _wellness(days: int, low_from: int | None = None) -> list[dict]:
    out = []
    for i in range(days):
        low = low_from is not None and i >= low_from
        out.append({"date": (date(2027, 1, 4) + timedelta(days=i)).isoformat(), "sleep_hours": 5.0 if low else 8.0,
                    "sleep_quality": 2 if low else 4, "soreness": 4 if low else 2, "energy": 2 if low else 4,
                    "body_weight_kg": 80.0})
    return out


def test_low_recovery_against_personal_baseline():
    w = _wellness(21, low_from=16)
    week3 = [r["date"] for r in w[14:21]]
    signals, info = analytics.low_recovery(w, week3, 3)
    assert signals and signals[0].type == "low_recovery" and info["low_days"] == 5
    assert analytics.low_recovery(_wellness(21), week3, 3)[0] == []


def test_weight_signal_needs_two_off_target_weeks():
    w = _wellness(21)                                                      # flat weight
    assert analytics.weight_signal(w, -0.5, 3)[0].type == "weight_off_target"
    assert analytics.weight_signal(w, 0.0, 3) == []
    assert analytics.weight_signal(w[:14], -0.5, 2) == []                  # only one weekly change so far


def test_low_recovery_sets_plateaus_aside():
    st = LogStore(":memory:")
    for r in _wellness(21, low_from=14):
        st.log_wellness("u", r["date"], r["sleep_hours"], r["sleep_quality"], r["soreness"], r["energy"], 80.0)
    for wk, d, reps in ((1, "2027-01-04", 8), (3, "2027-01-18", 6)):
        st.log_sets("u", d, wk, "Upper", [("dumbbell_bench_press", "main", 1, 30.0, reps, 2)])
    dates = [(date(2027, 1, 18) + timedelta(days=i)).isoformat() for i in range(7)]
    out = analytics.analyse(st, "u", 3, dates, None)
    types = [s["type"] for s in out["signals"]]
    assert types == ["low_recovery"] and "set aside" in out["notes"][0]


# ---------------------------------------------------------------- policy
def test_policy_rejects_what_the_signals_do_not_allow():
    signals = [Signal(type="plateau", target="dumbbell_bench_press", detail="", week=2)]
    proposed = [
        Adaptation(type="change_rep_scheme", signal="plateau", target="dumbbell_bench_press", evidence=""),
        Adaptation(type="calorie_adjust", signal="plateau", kcal_change=-100, evidence=""),       # wrong lever
        Adaptation(type="deload_forward", signal="low_recovery", evidence=""),                     # not detected
        Adaptation(type="swap_variation", signal="plateau", target="leg_press", evidence=""),     # not plateaued
    ]
    accepted, notes = policy.validate(proposed, signals)
    assert [a.type for a in accepted] == ["change_rep_scheme"]
    assert len(notes) == 3


def test_policy_caps_calorie_changes():
    signals = [Signal(type="weight_off_target", detail="", week=3)]
    too_big = [Adaptation(type="calorie_adjust", signal="weight_off_target", kcal_change=-400, evidence="")]
    assert policy.validate(too_big, signals)[0] == []
    d = policy.default_adaptations(signals, weight_target=-0.5, actual_change=0.0)
    assert d[0].type == "calorie_adjust" and d[0].kcal_change == -100


# ---------------------------------------------------------------- adaptations
def test_history_is_never_changed(block, lifter):
    new = adapt.new_version(block, 2, "test", current_week=3)
    adapt.change_rep_scheme(new, 3, "dumbbell_bench_press", lifter)
    for old_w, new_w in zip(block.weeks[:2], new.weeks[:2]):
        assert old_w == new_w
    assert new.weeks[2].sessions[0].exercises[0].rep_high != block.weeks[2].sessions[0].exercises[0].rep_high


def test_deload_forward_and_no_double_deload(block):
    new = adapt.new_version(block, 2, "", current_week=2)
    adapt.deload_forward(new, 3)
    assert "Deload" in new.weeks[2].focus and "Deload" not in new.weeks[3].focus
    assert sum(e.sets for s in new.weeks[2].sessions for e in s.exercises) < \
        sum(e.sets for s in block.weeks[2].sessions for e in s.exercises)
    again = adapt.new_version(block, 3, "", current_week=3)
    assert "already a deload" in adapt.deload_forward(again, 4)
    assert adapt.diff_blocks(block, again) == []


def test_missed_session_moves_to_offered_day(block, lifter):
    new = adapt.new_version(block, 2, "", current_week=2, days_done=0)
    note = adapt.move_session(new, 2, "Upper", "mon", ["sat"], lifter)
    assert "to sat" in note and "sat" in new.weeks[1].extra_days
    assert adapt.diff_blocks(block, new) == ["Week 2: 'Upper' moved mon -> sat"]
    assert not [v for v in rules.check_program(new, lifter) if v.rule == "R6"]


def test_travel_week_uses_only_travel_equipment(block, lifter):
    new = adapt.new_version(block, 2, "", current_week=2)
    adapt.travel_week(new, 3, ["dumbbell", "bands"], lifter)
    allowed = {"dumbbell", "bands", "bodyweight"}
    for s in new.weeks[2].sessions:
        for e in s.exercises:
            from fitpilot.tools import exercises as exlib
            assert set(exlib.get(e.exercise_id)["equipment"]) <= allowed, e.exercise_id
    assert not [v for v in rules.check_program(new, lifter) if v.rule == "R13"]
    diff = adapt.diff_blocks(block, new)
    assert len(diff) == 1 and diff[0].startswith("Week 3: travel version")


def test_pain_removal_and_safe_refill(block, lifter):
    new = adapt.new_version(block, 2, "", current_week=2, days_done=1)
    slots = adapt.remove_exercises(new, ["dumbbell_step_up"], week=2, after_day="tue")
    new.excluded_ids = ["dumbbell_step_up"]
    assert slots and all(s["exercise_id"] == "dumbbell_step_up" for s in slots)
    knee = lifter.model_copy(update={"injuries": [Injury(area="knee")]})
    adapt.fill_slots(new, slots, knee)
    assert not rules.r10_pain_exclusions(new, knee)
    lower = new.weeks[2].sessions[1]
    assert "dumbbell_step_up" not in {e.exercise_id for e in lower.exercises}
    assert len(lower.exercises) == 3                                       # the slot was filled
    # putting it back is caught by R10
    lower.exercises.append(ex("dumbbell_step_up"))
    assert rules.r10_pain_exclusions(new, knee)


def test_r10_red_flags():
    assert rules.r10_pain_red_flags("Sharp pain in my knee and it's swollen") == ["sharp", "swollen"]
    assert rules.r10_pain_red_flags("My knee ached a bit during step-ups") == []


def test_rules_skip_days_already_done(block, lifter):
    new = adapt.new_version(block, 2, "", current_week=2, days_done=0)      # Monday of week 2 is history
    new.excluded_ids = ["dumbbell_bench_press"]
    adapt.remove_exercises(new, ["dumbbell_bench_press"], week=2, after_day="mon")
    assert not rules.r10_pain_exclusions(new, lifter)                       # Monday's logged session is not judged


def test_cap_volume_repairs_r7(lifter):
    heavy = make_block([
        Session(name="A", day="mon", exercises=[ex("dumbbell_hip_thrust", 6, "main"), ex("glute_bridge", 6),
                                                ex("leg_press", 4, "main")]),
        Session(name="B", day="thu", exercises=[ex("dumbbell_hip_thrust", 6, "main"), ex("glute_bridge", 6)]),
    ], limit=None)
    new = adapt.new_version(heavy, 2, "", current_week=1)
    assert rules.r7_volume(new, lifter)
    assert adapt.cap_volume(new, 20).startswith("trimmed")
    assert not rules.r7_volume(new, lifter)


def test_calorie_adjustment(lifter):
    from fitpilot.tools import nutrition as nut
    from fitpilot.core.state import NutritionPlan

    p = lifter.model_copy(update={"goal": "fat_loss", "height_cm": 180, "diet": "omnivore"})
    targets = nut.compute_targets(p, 2, -20, 1.6)
    plan = NutritionPlan(version=1, rationale="", targets=targets, meals=[], day_totals={}, training_days=2)
    new = adapt.adjust_calories(plan, p, -100, 2)
    assert targets.kcal - 110 <= new.targets.kcal <= targets.kcal - 90
    assert new.targets.weekly_change_kg < targets.weekly_change_kg
    assert new.diff and "-100" in new.diff[0]


# ---------------------------------------------------------------- whole simulated weeks (offline LLM)
def _simulate(persona: str, script: str, weeks: int):
    from fitpilot.graph import memory_checkpointer
    from fitpilot.progress.simulate import run_simulation

    return run_simulation(persona, script, weeks=weeks, store=LogStore(":memory:"),
                          checkpointer=memory_checkpointer(), save_trace=False)


def test_e1_replans_after_each_event():
    res = _simulate("P02", "E1", 4)
    v = res.values
    reasons = [b.reason for b in v["program_history"]]
    assert v["status"] == "approved" and res.stopped is None and res.days == 28
    assert "missed session" in reasons
    assert any(r.startswith("R10") for r in reasons)
    assert any("travel" in r for r in reasons)
    assert any(r.startswith("plateau") for r in reasons)
    final = v["program_history"][v["approved_version"] - 1]
    coming = {e.exercise_id for _, s in rules.active_sessions(final) for e in s.exercises}
    assert "dumbbell_step_up" not in coming
    texts = " ".join(m.text for m in v["chat"])
    assert "already a deload" in texts                                     # low recovery, but week 4 is a deload
    errors = [e for e in v["trace"] if e.kind == "error"]
    assert errors == []


def test_e2_red_flag_pain_refers_and_stops():
    res = _simulate("P02", "E2", 2)
    assert res.values["status"] == "referred"
    assert res.stopped and "referred" in res.stopped
    assert "doctor or physiotherapist" in res.values["chat"][-1].text


def test_e3_low_adherence_and_weight_stall():
    res = _simulate("P09", "E3", 4)
    v = res.values
    assert any("shorten_sessions" in b.reason for b in v["program_history"])
    nh = v["nutrition_history"]
    assert "weight_off_target" in nh[-1].reason and nh[-1].targets.kcal < nh[-2].targets.kcal
    assert "(-100)" in nh[-1].diff[0]
    assert v["approved_nutrition_version"] == nh[-1].version
