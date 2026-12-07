"""Nutrition maths, rules R8/R9/R12 and the Nutrition Coach in the agent loop."""
import pytest

from fitpilot.agents.nutrition import fallback_meals
from fitpilot.core.state import Meal, MealItem, NutritionPlan, UserProfile
from fitpilot.safety import rules
from fitpilot.tools import nutrition as nut

from test_graph_flow import run_persona, trace_texts


@pytest.fixture
def man() -> UserProfile:
    return UserProfile(age=30, sex="male", height_cm=180, weight_kg=80, goal="fat_loss", days_per_week=4,
                       diet_type="omnivore", foods_to_avoid=[])


def plan_for(p: UserProfile, adj=None, ppk=None, meals=None) -> NutritionPlan:
    t = nut.compute_targets(p, 4, adj, ppk)
    ms, totals, _ = nut.build_meals(meals or fallback_meals(p), t, p)
    return NutritionPlan(version=1, targets=t, rationale="", meals=ms, day_totals=totals)


def test_mifflin_st_jeor_matches_hand_calculation(man):
    assert nut.bmr_mifflin(man) == 10 * 80 + 6.25 * 180 - 5 * 30 + 5          # 1780
    t = nut.compute_targets(man, 4)
    assert t.tdee == round(1780 * 1.465) and t.adjustment_pct == -20 and t.protein_g == 128


def test_safe_targets_respect_floor_and_rate(man):
    small = UserProfile(age=60, sex="female", height_cm=150, weight_kg=45, goal="fat_loss", days_per_week=2)
    t = nut.safe_targets(small, 2)
    assert t.kcal >= 1200 and nut.target_warnings(t, small) == []
    assert nut.target_warnings(nut.safe_targets(man, 4), man) == []


def test_portions_are_scaled_to_targets(man):
    p = plan_for(man)
    assert abs(p.day_totals["kcal"] - p.targets.kcal) <= 0.1 * p.targets.kcal
    assert p.day_totals["protein_g"] >= 0.9 * p.targets.protein_g
    assert rules.check_nutrition(p, man) == [] or all(v.rule == "R11" for v in rules.check_nutrition(p, man))


def test_r8_r9_r12_catch_unsafe_plans(man):
    assert {v.rule for v in rules.r9_rate_of_loss(plan_for(man, adj=-40), man)} == {"R9"}
    tiny = UserProfile(age=40, sex="female", height_cm=155, weight_kg=50, goal="fat_loss")
    assert rules.r8_calorie_floor(plan_for(tiny, adj=-30), tiny)
    assert any("g/kg" in v.message for v in rules.r12_nutrition_consistency(plan_for(man, ppk=3.0), man))
    vegan = man.model_copy(update={"diet_type": "vegan"})
    meaty = plan_for(man, meals=[Meal(name="Lunch", items=[MealItem(food_id="chicken_breast", grams=200)])])
    assert any("not allowed" in v.message for v in rules.r12_nutrition_consistency(meaty, vegan))


def test_diet_and_avoid_list_are_respected():
    p = UserProfile(diet_type="omnivore", foods_to_avoid=["dairy"])
    items = [i.food_id for m in fallback_meals(p) for i in m.items]
    assert not any("dairy" in nut.foods()[f]["allergens"] for f in items)
    vegan = UserProfile(diet_type="vegan", foods_to_avoid=[])
    assert all(nut.foods()[i.food_id]["diet"] == "vegan" for m in fallback_meals(vegan) for i in m.items)
    assert all(f["id"] != "chicken_breast" for g in nut.lookup(vegan)["results"].values() for f in g)


def test_aggressive_diet_is_capped_by_review_and_revised():
    """P09 asks for the most aggressive diet: R9 rejects v1, the Nutrition Coach revises, the user approves v2."""
    v = run_persona("P09").values
    assert v["status"] == "approved" and v["approved_nutrition_version"] == 2
    assert any("R9 violated" in t for t in trace_texts(v, "safety_reviewer", "decision"))
    assert rules.check_nutrition(v["nutrition"], v["profile"]) == []
    # agents collaborated: the designer's training load reached the nutrition coach
    assert any("training_load" in t for t in trace_texts(v, "program_designer", "message"))
    assert v["nutrition"].training_days == len(v["program"].sessions)
    assert {c.decision for c in v["nutrition"].citations} >= {"energy_target", "protein_target"}


def test_program_citations_pass_r11():
    v = run_persona("P01").values
    assert {c.decision for c in v["program"].citations} >= {"split", "volume", "deload"}
    assert all(c.source_id in v["program"].retrieved_ids for c in v["program"].citations)


def test_knowledge_base_outage_still_yields_a_labelled_plan(monkeypatch):
    monkeypatch.setenv("FAULT_INJECT", "retrieve_knowledge")
    v = run_persona("P01").values
    assert v["status"] == "approved"
    assert v["program"].retrieval_error and v["program"].citations == []


def test_nutrition_without_body_data_asks_intake_first():
    """A later request for meals: the Nutrition Coach lacks weight/height and re-plans via Intake."""
    from fitpilot.runner import Runner

    runner = Runner("late-nutrition", save_trace=False)
    pending = runner.send("I want to build muscle. Beginner, 3 days a week, Monday Wednesday Friday, 60 minutes, "
                          "full gym, injuries: none, I'm 28")
    answers = iter(["No to all of them.", "Yes, that's right."])
    while pending and pending["kind"] == "question":
        pending = runner.resume(next(answers, "Yes, that's right."))
    assert pending["kind"] == "approval"
    runner.resume({"decision": "approve", "comment": ""})
    pending = runner.send("Can you also give me a meal plan?")
    assert pending["kind"] == "question" and {"weight_kg", "height_cm"} <= set(pending["fields"])
    pending = runner.resume("I'm male, 178 cm, 75 kg, I eat everything, avoid: none.")
    while pending and pending["kind"] == "question":
        pending = runner.resume("Yes, that's right.")
    assert pending["kind"] == "approval" and runner.values["nutrition"] is not None
