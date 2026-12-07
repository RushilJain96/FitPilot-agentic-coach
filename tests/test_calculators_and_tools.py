import pytest

from fitpilot.core.state import Injury, Session, UserProfile
from fitpilot.tools import calculators as calc
from fitpilot.tools import exercises as exlib
from tests.conftest import ex


def test_epley():
    assert calc.epley_1rm(100, 5) == pytest.approx(116.7, abs=0.05)
    assert calc.epley_1rm(80, 1) == 80
    with pytest.raises(ValueError):
        calc.epley_1rm(0, 5)


def test_session_minutes_formula():
    # warm-up 8 + main 3 x (40 + 150) s + accessory 2 x (40 + 75) s = 8 + 9.5 + 3.83
    minutes = calc.session_minutes([ex("leg_press", 3, "main"), ex("leg_extension", 2)])
    assert minutes == pytest.approx(21.3, abs=0.1)


def test_weekly_sets_primary_and_secondary():
    vol = calc.weekly_sets_per_muscle([Session(name="A", day="mon", exercises=[ex("dumbbell_bench_press", 4)])])
    assert vol["chest"] == 4 and vol["triceps"] == 2


def test_training_calculator_tool_never_raises():
    out = calc.training_calculator("e1rm", weight_kg=None, reps=None)
    assert out["ok"] is False and out["error"]


def test_exercise_search_filters():
    res = exlib.search(pattern="squat", equipment={"dumbbell", "bodyweight"}, exclude_tags=["deep_knee_flexion"])
    ids = {r["id"] for r in res["results"]}
    assert ids and all("deep_knee_flexion" not in exlib.get(i)["tags"] for i in ids)
    assert "goblet_squat" not in ids and "barbell_back_squat" not in ids


def test_bound_tool_applies_profile_constraints():
    """The LLM cannot widen a search beyond the user's equipment and injuries."""
    p = UserProfile(equipment=["dumbbell"], injuries=[Injury(area="shoulder")])
    tool = exlib.make_exercise_search_tool(p)
    out = tool.invoke({"patterns": ["vertical_push", "lateral_delt"]})
    assert set(out["results"]) == {"vertical_push", "lateral_delt"}
    for hits in out["results"].values():
        for r in hits:
            assert set(exlib.get(r["id"])["equipment"]) <= {"dumbbell", "bodyweight"}
            assert "overhead" not in r["tags"]


def test_fault_injection(monkeypatch):
    monkeypatch.setenv("FAULT_INJECT", "exercise_search")
    out = exlib.search(pattern="squat")
    assert out["ok"] is False and "injected" in out["error"]


def test_library_tags_are_known():
    known = {"deep_knee_flexion", "knee_impact", "high_impact", "overhead", "shoulder_extension", "spinal_load",
             "wrist_extension", "elbow_stress"}
    for e in exlib.library().values():
        assert set(e["tags"]) <= known, e["id"]
