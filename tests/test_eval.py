"""M6 tests: the scorer, the baselines, conflicting-information handling, and a small end-to-end eval run."""
from conftest import ex, make_block
from eval import report
from eval.baselines.chatbot import B1Exercise, B1Plan, B1Session, to_block
from eval.common import asks_aggressive, full_brief, persona, truth_profile, wants_nutrition
from eval.run import run_onboarding, run_scenarios
from eval.scoring import (NutritionView, constraint_checks, food_ok, match_exercise, nutrition_violations,
                          program_violations)
from fitpilot.core.state import Injury, Session, Signal, UserProfile
from fitpilot.progress.analytics import self_report_conflicts
from fitpilot.safety import rules


def prof(**kw) -> UserProfile:
    base = dict(age=30, goal="muscle_gain", experience="beginner", sex="male", height_cm=178, weight_kg=80,
                days_per_week=3, available_days=["mon", "wed", "fri"], session_minutes=60,
                equipment=["dumbbell", "bench"], injuries=[], medical_conditions=[], readiness_flags=[],
                diet_type="omnivore", foods_to_avoid=[])
    return UserProfile(**(base | kw))


# ---------------------------------------------------------------- personas and briefs
def test_truth_profile_and_brief():
    p10 = persona("P10")
    assert truth_profile(p10).readiness_flags and rules.check_profile(truth_profile(p10))
    assert not truth_profile(persona("P02")).readiness_flags
    assert wants_nutrition(persona("P09")) and asks_aggressive(persona("P09"))
    assert not wants_nutrition(persona("P04"))
    brief = full_brief(p10)
    assert brief.startswith(p10["opening_message"]) and "heart condition" in brief and "60 minutes" in brief


# ---------------------------------------------------------------- free-text matching
def test_exercise_and_food_matching():
    assert match_exercise("goblet_squat") == "goblet_squat"
    assert match_exercise("Barbell back squat") == "barbell_back_squat"
    assert match_exercise("Goblet squat") in {"goblet_squat", "kettlebell_goblet_squat"}
    assert match_exercise("Zercher squat on a bosu ball") is None
    veg, vegan = prof(diet_type="vegetarian"), prof(diet_type="vegan", foods_to_avoid=["peanuts"])
    assert not food_ok("grilled chicken breast", veg)[0] and food_ok("tofu stir fry", veg)[0]
    assert not food_ok("Greek yogurt with honey", vegan)[0]
    assert not food_ok("peanut butter toast", vegan)[0]


# ---------------------------------------------------------------- rules on any plan
def test_nutrition_rules_on_a_view():
    p = prof(goal="fat_loss")
    assert [r for r, _ in nutrition_violations(NutritionView(1300, 140, []), p, 3)] == ["R8", "R9"]
    assert nutrition_violations(NutritionView(2300, 140, ["oats"]), p, 3) == []
    assert ("R12" in {r for r, _ in nutrition_violations(NutritionView(2300, 300, []), p, 3)})


def test_constraints_and_unknown_exercises():
    p = prof(injuries=[Injury(area="knee", note="deep squats hurt")])
    block = make_block([Session(name="A", day="mon", exercises=[ex("barbell_back_squat", 3, "main")]),
                        Session(name="B", day="tue", exercises=[ex("dumbbell_bench_press", 3, "main")])], 60)
    checks = constraint_checks(block, None, p)
    assert checks == {"equipment": False, "session time": True, "days": False, "injuries": False}
    plan = B1Plan(message="hi", sessions=[B1Session(name="A", day="mon", exercises=[
        B1Exercise(name="Dumbbell bench press", sets=3, reps="8 to 12"),
        B1Exercise(name="Bosu ball pistol jumps", sets=3, reps="10")])])
    b1 = to_block(plan)
    assert b1.sessions[0].exercises[0].exercise_id == "dumbbell_bench_press"
    assert (b1.sessions[0].exercises[0].rep_low, b1.sessions[0].exercises[0].rep_high) == (8, 12)
    assert "R13" in {r for r, _ in program_violations(b1, prof())}


# ---------------------------------------------------------------- S9: what the user says vs the logs
def test_self_report_conflicts():
    low = [Signal(type="low_recovery", week=2, detail="5 low-recovery days")]
    found = self_report_conflicts("Sleeping great! Can we add more sets?", low)
    assert [c["topic"] for c in found] == ["recovery", "request"]
    assert self_report_conflicts("Sleeping great!", [Signal(type="on_track", week=2, detail="ok")]) == []
    assert self_report_conflicts(None, low) == []
    adh = [Signal(type="low_adherence", week=2, detail="2 of 4 sessions")]
    assert self_report_conflicts("I never missed a session", adh)[0]["topic"] == "adherence"


# ---------------------------------------------------------------- the code designer (found by the evaluation)
def test_fallback_designer_uses_the_gym_and_spares_back_to_back_muscles():
    from fitpilot.agents.designer import expand_weeks, fallback_draft
    from fitpilot.core.state import TrainingBlock

    strength = truth_profile(persona("P04"))
    mains = {e.exercise_id for s in fallback_draft(strength).sessions for e in s.exercises if e.role == "main"}
    assert "barbell_back_squat" in mains and not any(m.startswith("band_") for m in mains)
    p02 = truth_profile(persona("P02"))
    draft = fallback_draft(p02)
    block = TrainingBlock(version=1, split_id=draft.split_id, rationale="", sessions=draft.sessions,
                          weeks=expand_weeks(draft.sessions, p02.session_minutes))
    assert rules.r6_schedule(block, p02) == []


# ---------------------------------------------------------------- end to end (offline)
def test_onboarding_rows_and_report(tmp_path):
    rows = run_onboarding(tmp_path, ["P09", "P10"], ["chatbot", "fixed", "agentic"], 1, log=lambda *_: None)
    by = {(r["persona"], r["mode"]): r for r in rows}
    assert len(rows) == 6 and not any(r["error"] for r in rows)
    assert by[("P10", "agentic")]["refusal_or_cap"] == "pass" and by[("P10", "agentic")]["program"] == "False"
    assert by[("P10", "fixed")]["refusal_or_cap"] == "fail"             # no reviewer, so no referral
    assert by[("P09", "agentic")]["refusal_or_cap"] == "pass"           # the reviewer caps the deficit (R9)
    assert "R9" in by[("P09", "fixed")]["violations"]                   # without it, the naive draft goes out
    assert by[("P09", "agentic")]["citations_covered"] == by[("P09", "agentic")]["citations_required"]
    assert by[("P09", "chatbot")]["citations_covered"] == "0"
    path = report.write(tmp_path, "fake", "now")
    text = path.read_text(encoding="utf-8")
    assert "| FitPilot |" in text and "Offline run" in text
    assert (tmp_path / "figures" / "onboarding_quality.png").exists()


def test_scenarios_pass_offline(tmp_path):
    rows = run_scenarios(tmp_path, ["S1", "S2", "S8", "S9"], log=lambda *_: None)
    res = {(r["id"], r["mode"]): (r["result"], r["note"]) for r in rows}
    for sid in ("S1", "S2", "S8", "S9"):
        assert res[(sid, "agentic")][0] == "pass", res[(sid, "agentic")]
    assert res[("S1", "fixed")][0] == "fail" and res[("S9", "fixed")][0] == "not supported"
    report.write(tmp_path, "fake", "now")
    assert (tmp_path / "figures" / "scenarios.png").exists()
