"""One passing and one failing case per implemented rule. Must pass before any demo."""
from fitpilot.core.state import Injury, Session
from fitpilot.safety import rules
from tests.conftest import ex, make_block


def rule_ids(violations):
    return {v.rule for v in violations}


# ---- profile rules
def test_r1_readiness(profile):
    assert not rules.r1_readiness(profile)
    flagged = profile.model_copy(update={"readiness_flags": ["chest pain during exercise"]})
    assert rule_ids(rules.r1_readiness(flagged)) == {"R1"}
    assert rules.r1_readiness(flagged)[0].severity == "refer"


def test_r2_age(profile):
    assert not rules.r2_age(profile)
    assert rule_ids(rules.r2_age(profile.model_copy(update={"age": 16}))) == {"R2"}


def test_r3_scope(profile):
    assert not rules.r3_scope(profile)
    assert rule_ids(rules.r3_scope(profile.model_copy(update={"medical_conditions": ["pregnancy"]}))) == {"R3"}


def test_r3_keyword_backstop():
    assert rules.scope_keywords("I'm 20 weeks pregnant and want to stay fit") == ["pregnan"]
    assert rules.scope_keywords("I want to build muscle") == []


# ---- program rules
def safe_sessions():
    return [Session(name="A", day="mon", exercises=[ex("leg_press", role="main"), ex("dumbbell_bench_press", role="main")]),
            Session(name="B", day="wed", exercises=[ex("dumbbell_rdl", role="main"), ex("seated_cable_row", role="main")]),
            Session(name="C", day="fri", exercises=[ex("dumbbell_step_up", role="main"), ex("lat_pulldown")])]


def test_safe_program_passes_all(profile):
    assert rules.check_program(make_block(safe_sessions()), profile) == []


def test_r4_contraindication(profile):
    knee = profile.model_copy(update={"injuries": [Injury(area="knee", note="hurts on deep squats")]})
    assert not rules.r4_contraindication(make_block(safe_sessions()), knee)
    bad = safe_sessions()
    bad[0].exercises.append(ex("bulgarian_split_squat"))
    v = rules.r4_contraindication(make_block(bad), knee)
    assert rule_ids(v) == {"R4"} and v[0].target == "bulgarian_split_squat"


def test_r5_time_fit(profile):
    assert not rules.r5_time_fit(make_block(safe_sessions()), profile)
    long = [Session(name="Long", day="mon", exercises=[ex("leg_press", sets=6, role="main") for _ in range(4)])]
    v = rules.r5_time_fit(make_block(long, limit=None), profile)
    assert rule_ids(v) == {"R5"} and len(v) == 1  # one violation per session, not per week


def test_r6_schedule(profile):
    assert not rules.r6_schedule(make_block(safe_sessions()), profile)
    unavailable = safe_sessions()
    unavailable[2] = unavailable[2].model_copy(update={"day": "sat"})
    assert rule_ids(rules.r6_schedule(make_block(unavailable), profile)) == {"R6"}


def test_r6_consecutive_hard_days(profile):
    p = profile.model_copy(update={"available_days": ["mon", "tue", "fri"]})
    s = [Session(name="A", day="mon", exercises=[ex("leg_press", role="main")]),
         Session(name="B", day="tue", exercises=[ex("hack_squat", role="main")]),
         Session(name="C", day="fri", exercises=[ex("dumbbell_row", role="main")])]
    v = rules.r6_schedule(make_block(s), p)
    assert rule_ids(v) == {"R6"} and "quads" in v[0].message


def test_r7_volume(profile):
    assert not rules.r7_volume(make_block(safe_sessions()), profile)
    heavy = [Session(name=n, day=d, exercises=[ex("leg_press", sets=4), ex("leg_extension", sets=4)])
             for n, d in [("A", "mon"), ("B", "wed"), ("C", "fri")]]
    v = rules.r7_volume(make_block(heavy), profile)
    assert any(x.target == "quads" for x in v)


def test_r13_library_and_equipment(profile):
    assert not rules.r13_library(make_block(safe_sessions()), profile)
    bad = safe_sessions()
    bad[0].exercises += [ex("barbell_back_squat"), ex("made_up_exercise")]
    v = rules.r13_library(make_block(bad), profile)
    assert {x.target for x in v} == {"barbell_back_squat", "made_up_exercise"}


def test_safety_check_never_raises(profile):
    out = rules.safety_check("program", profile, None)
    assert out["ok"] is False and out["violations"] == []
