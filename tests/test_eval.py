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


# ---------------------------------------------------------------- found by the first real-model pilot (D55)
def test_goal_check_replans_when_the_planner_stops_early(offline_llm):
    """Groq's planner listed only gather + screen; every task finished and the run ended with no plan."""
    from fitpilot.core.llm import ScriptedLLM, set_llm
    from fitpilot.core.state import PlanPatch, TaskProposal
    from fitpilot.progress.simulate import run_simulation
    from fitpilot.progress.store import LogStore
    from fitpilot.sim.fake_llm import default_responder
    from fitpilot.tools.calendar import MockCalendar

    def forgetful(agent, kind, messages, schema):
        if schema is PlanPatch and "Trigger: new goal" in messages[-1].content:
            return PlanPatch(goal_summary="build muscle", rationale="profile first",
                             add=[TaskProposal(type="gather_requirements", reason="profile"),
                                  TaskProposal(type="screen_readiness", reason="screen")])
        if schema is PlanPatch and "goal check" in messages[-1].content:
            return PlanPatch(goal_summary="", rationale="still forgetting", add=[])
        return default_responder(agent, kind, messages, schema)

    set_llm(ScriptedLLM(forgetful))
    sim = run_simulation("P02", None, weeks=0, store=LogStore(":memory:"), calendar=MockCalendar(":memory:"),
                         save_trace=False)
    texts = [e.text for e in sim.values["trace"]]
    assert any(t.startswith("goal check: all tasks are done but the goal is not met") for t in texts)
    assert any(t.startswith("inserted design_program") for t in texts)
    assert sim.values["status"] == "approved" and sim.values["approved_version"]


def test_groq_json_rejection_is_retried_once():
    from langchain_core.messages import AIMessage, HumanMessage

    from fitpilot.core.llm import LLMClient, LLMError
    from fitpilot.core.state import PlanPatch

    class Runnable:
        def __init__(self, fails):
            self.fails = fails

        def invoke(self, msgs):
            if self.fails:
                self.fails -= 1
                raise RuntimeError("Error code: 400 - {'error': {'code': 'json_validate_failed'}}")
            return {"parsed": PlanPatch(goal_summary="", rationale="ok", add=[]), "raw": AIMessage("{}")}

    class Model:
        def __init__(self, fails):
            self.r = Runnable(fails)

        def with_structured_output(self, schema, **kw):
            return self.r

    client = LLMClient(Model(1), "test", max_calls=10)
    assert client.structured("planner", [HumanMessage("hi")], PlanPatch).rationale == "ok"
    assert client.usage.calls == 2
    try:
        LLMClient(Model(2), "test", max_calls=10).structured("planner", [HumanMessage("hi")], PlanPatch)
        raise AssertionError("two rejections must fail")
    except LLMError:
        pass


def test_chatbot_days_in_words_are_normalised():
    plan = B1Plan(message="hi", sessions=[
        B1Session(name="A", day="Monday", exercises=[B1Exercise(name="Goblet squat", sets=0, reps="10")]),
        B1Session(name="B", day="Thurs.", exercises=[B1Exercise(name="Push-up", sets=12, reps="8-12")])])
    block = to_block(plan)
    assert [s.day for s in block.sessions] == ["mon", "thu"]
    assert [e.sets for s in block.sessions for e in s.exercises] == [1, 8]
