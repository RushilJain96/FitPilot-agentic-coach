from fitpilot.agents import intake
from fitpilot.core.state import Injury, ProfileExtraction, Task, UserProfile


def test_required_fields_depend_on_planned_tasks():
    base = intake.required_fields([Task(id="d", type="design_program", owner="program_designer")])
    with_food = intake.required_fields([Task(id="n", type="plan_nutrition", owner="nutrition")])
    assert "diet_type" not in base and "diet_type" in with_food


def test_conflict_days_vs_availability():
    p = UserProfile(days_per_week=5, available_days=["mon", "wed", "fri"])
    assert [c.code for c in intake.detect_conflicts(p)] == ["days_vs_availability"]
    resolved, note = intake.default_resolution("days_vs_availability", p)
    assert resolved.days_per_week == 3 and "3" in note


def test_conflict_time_vs_goal():
    p = UserProfile(goal="strength", session_minutes=30)
    assert [c.code for c in intake.detect_conflicts(p)] == ["time_vs_goal"]
    assert not intake.detect_conflicts(p.model_copy(update={"session_minutes": 60}))


def test_merge_keeps_known_fields_and_records_changes():
    p = UserProfile(age=30, goal="fat_loss")
    merged, changes = intake.merge(p, ProfileExtraction(goal="muscle_gain", injuries=[Injury(area="knee")]))
    assert merged.age == 30 and merged.goal == "muscle_gain" and merged.injuries[0].area == "knee"
    assert len(changes) == 2


def test_empty_list_means_none_not_unknown():
    merged, _ = intake.merge(UserProfile(), ProfileExtraction(injuries=[]))
    assert merged.injuries == [] and merged.age is None
