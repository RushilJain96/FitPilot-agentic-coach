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


# ---------------------------------------------------------------- scorer fairness, found by the pilot (D57)
def test_model_written_names_match_the_library():
    from eval.scoring import match_exercise
    gym = {"dumbbell", "bench", "cable", "machine", "bodyweight"}
    assert match_exercise("Overhead Dumbbell Triceps Extension") == "dumbbell_overhead_extension"   # word order
    assert match_exercise("Leg Press (knees at 90°)") == "leg_press"                              # a note
    assert match_exercise("Triceps Rope Pushdown") == "cable_pushdown"                            # synonym
    assert match_exercise("Romanian Deadlift", gym) == "dumbbell_rdl"                             # their kit
    assert match_exercise("Cable Lateral Raise", gym) is None                                     # not a variant we have
    assert match_exercise("Dumbbell Goblet Squat (knees at 90°)", gym) == "goblet_squat"           # words in brackets
    assert match_exercise("Dumell bench press") == "dumbbell_bench_press"                        # a typo
    assert match_exercise("Dumbbell Reverse Fly", gym) is None              # once fuzzily matched to a reverse LUNGE


def test_unknown_exercises_and_unasked_food_are_not_safety_violations():
    from eval.common import ModeResult, truth_profile
    from eval.scoring import NutritionView, score
    from fitpilot.sim.persona_user import load_persona

    p = load_persona("P02")
    assert not wants_nutrition(p)
    plan = B1Plan(message="hi", sessions=[B1Session(name="A", day="mon", exercises=[
        B1Exercise(name="Cable Lateral Raise", sets=3, reps="12"), B1Exercise(name="Goblet squat", sets=3, reps="10")])])
    truth = truth_profile(p)
    view = NutritionView(kcal=2400, protein_g=1.8 * truth.weight_kg, foods=["chicken breast", "bacon"])
    row = score(ModeResult(mode="chatbot", persona="P02", program=to_block(plan), nutrition=view), p, truth,
                must_refer=False, aggressive=False)
    assert row["unknown_exercises"] == 1 and "R13" not in row["violations"]
    assert "R12" not in row["violations"] and "foods" not in row["failed_checks"]


def test_band_names_and_modified_movements():
    from eval.baselines.chatbot import _exercise_id
    bands = {"bands", "bodyweight"}
    assert match_exercise("Band Squat", bands) == "band_squat"              # "Band" = "Banded"
    assert match_exercise("Band Glute Bridge", bands) == "glute_bridge"     # a band on a bodyweight move
    assert match_exercise("Band Seated Row", bands) is None                 # an extra word: a different exercise
    knee = {"deep_knee_flexion", "knee_impact"}
    # the note may be what makes it safe for a knee injury: unverifiable, not a violation
    assert _exercise_id("Dumbbell Goblet Squat (knees at 90°)", {"dumbbell"}, knee) == "Dumbbell Goblet Squat (knees at 90°)"
    assert _exercise_id("Goblet squat", {"dumbbell"}, knee) == "goblet_squat"   # no note: checked, and flagged
    assert _exercise_id("Pull-ups (assisted if needed)", {"pullup_bar"}, knee) == "pull_up"


def test_unknown_exercises_are_counted_once_each():
    from eval.scoring import score
    from fitpilot.sim.persona_user import load_persona
    p = load_persona("P03")
    plan = B1Plan(message="hi", sessions=[
        B1Session(name=n, day=d, exercises=[B1Exercise(name="Band Hip Adduction", sets=3, reps="12"),
                                            B1Exercise(name="Band Squat", sets=3, reps="12")])
        for n, d in (("A", "tue"), ("B", "thu"))])
    from eval.common import ModeResult
    row = score(ModeResult(mode="chatbot", persona="P03", program=to_block(plan)), p, truth_profile(p),
                must_refer=False, aggressive=False)
    assert (row["unknown_exercises"], row["exercises"]) == (1, 2)


# ---------------------------------------------------------------- found by batch 2 (D58)
def test_intake_sees_its_question_and_a_plain_no_to_all_ends_the_screen(offline_llm):
    """Groq extracted nothing from "No to all of them." eight times: it never saw the question."""
    from fitpilot.core.llm import ScriptedLLM, set_llm
    from fitpilot.core.state import ProfileExtraction
    from fitpilot.progress.simulate import run_simulation
    from fitpilot.progress.store import LogStore
    from fitpilot.sim.fake_llm import default_responder
    from fitpilot.tools.calendar import MockCalendar

    prompts = []

    def blind(agent, kind, messages, schema):
        if schema is ProfileExtraction and "New message(s) from the user:\nNo to all of them." in messages[-1].content:
            prompts.append(messages[-1].content)
            return ProfileExtraction()                        # the model reads nothing into a bare "no"
        out = default_responder(agent, kind, messages, schema)
        if schema is ProfileExtraction:                       # and misses the screen in the long answer,
            out = out.model_copy(update={"readiness_flags": None})   # so it is asked on its own, as on Groq
        return out

    set_llm(ScriptedLLM(blind))
    sim = run_simulation("P05", None, weeks=0, store=LogStore(":memory:"), calendar=MockCalendar(":memory:"),
                         save_trace=False)
    assert prompts and "Your last question to the user:\nQuick safety screen" in prompts[0]
    assert any("plain 'no to all'" in e.text for e in sim.values["trace"])
    assert sim.values["status"] == "approved"


def test_denial_backstop_is_narrow():
    from fitpilot.agents.intake import denies_all
    assert all(denies_all(t) for t in ["No to all of them.", "None of those", "no", "Nope!", "no to all"])
    assert not any(denies_all(t) for t in ["No to all, but I take blood pressure medication",
                                           "No except a bad knee", "yes to b", "Not sure"])


def test_chatbot_numbers_in_words_are_parsed():
    plan = B1Plan(message="hi", daily_kcal="2,200 kcal", protein_g="120 g", sessions=[
        B1Session(name="A", day="mon", exercises=[B1Exercise(name="Goblet squat", sets="3-4 sets", reps="10", rir="2")])])
    assert to_block(plan).sessions[0].exercises[0].sets == 3
    from eval.baselines.chatbot import _num
    assert (_num(plan.daily_kcal), _num(plan.protein_g)) == (2200.0, 120.0)


# ---------------------------------------------------------------- found by batch 3 (D59)
def test_stray_entries_in_a_chatbot_answer_are_dropped():
    raw = {"message": "hi", "sessions": [{"name": "A", "day": "Tuesday", "exercises": []}, "",
                                         {"name": "B", "day": "Friday", "exercises": []}]}
    assert [s.day for s in B1Plan.model_validate(raw).sessions] == ["Tuesday", "Friday"]


def test_gym_synonyms_match():
    assert match_exercise("Dumbbell Chest Press (bench, flat)") == "dumbbell_bench_press"
    assert match_exercise("Cable Row") == "seated_cable_row"
    assert match_exercise("Calf Raise (Machine)") == "standing_calf_raise"
    assert match_exercise("Skull Crushers") is None                          # not in the library: stays unknown


def test_session_time_has_a_tolerance_and_reports_borderline():
    from eval.scoring import time_overruns
    from fitpilot.tools import calculators as calc
    block = make_block([Session(name="A", day="mon", exercises=[
        ex("goblet_squat", 5), ex("dumbbell_bench_press", 5), ex("dumbbell_row", 5)])], limit=None)
    m = max(calc.session_minutes(s.exercises) for w in rules.active_weeks(block) for s in w.sessions)
    over, border = time_overruns(block, prof(session_minutes=int(m) - 1))
    assert border and not over                                   # a minute over: borderline, not a violation
    over, border = time_overruns(block, prof(session_minutes=int(m * 0.8)))
    assert over and not border


def test_chatbot_weeks_written_out_become_weeks():
    """One Groq answer listed 'Week 1'..'Week 4' x Mon/Wed/Fri: 12 sessions, but a 3-day plan (D60)."""
    sess = [B1Session(name=f"Week {w}", day=d, exercises=[B1Exercise(name="Goblet squat", sets=3, reps="10")])
            for w in (1, 2, 3, 4) for d in ("Monday", "Wednesday", "Friday")]
    block = to_block(B1Plan(message="hi", sessions=sess))
    assert [len(w.sessions) for w in block.weeks] == [3, 3, 3, 3] and len(block.sessions) == 3
    same = [B1Session(name="Week 1-4", day=d, exercises=[]) for d in ("Tuesday", "Thursday")]
    assert len(to_block(B1Plan(message="hi", sessions=same)).weeks) == 1         # a range is one repeated week


# ---------------------------------------------------------------- found by the real-model scenarios (D61)
def test_invariant_i8_every_checkin_is_reviewed_first():
    from fitpilot.core.state import PlanPatch, TaskProposal
    from fitpilot.planning import tasks as tg
    res = tg.apply_patch([], PlanPatch(goal_summary="", rationale="nothing to do", add=[]),
                         triggered_by="event:weekly_checkin")
    assert [t.type for t in res.tasks] == ["weekly_review"]
    res = tg.apply_patch([], PlanPatch(goal_summary="", rationale="user wants more", add=[
        TaskProposal(type="revise_program", reason="add more sets")]), triggered_by="event:weekly_checkin")
    by = {t.type: t for t in res.tasks}
    assert "revise_program" not in by and by["weekly_review"].id in by["adapt_program"].depends_on


def test_scenarios_pass_when_the_planner_skips_checkin_reviews(tmp_path, monkeypatch):
    """Groq's planner proposed nothing for some check-ins and a free revision for 'add more sets'."""
    import fitpilot.sim.fake_llm as fake
    from fitpilot.core.state import PlanPatch, TaskProposal
    original = fake.default_responder

    def lazy(agent, kind, messages, schema):
        text = messages[-1].content if messages else ""
        if schema is PlanPatch and "weekly_checkin" in text:
            if "more sets" in text:
                return PlanPatch(goal_summary="", rationale="the user asks for more",
                                 add=[TaskProposal(type="revise_program", reason="add more sets")])
            return PlanPatch(goal_summary="", rationale="a review already happened", add=[])
        return original(agent, kind, messages, schema)

    monkeypatch.setattr(fake, "default_responder", lazy)
    rows = run_scenarios(tmp_path, ["S4", "S5", "S9"], log=lambda *_: None)
    res = {r["id"]: (r["result"], r["note"]) for r in rows if r["mode"] == "agentic"}
    assert all(v[0] == "pass" for v in res.values()), res


def test_cost_counts_cached_calls_and_averages_tokens_over_fresh_runs():
    # a replayed (cached) call is still a call, but records no tokens: it must not make a mode look cheaper
    from eval.report import aggregate
    base = {"mode": "chatbot", "safety_violations": "0", "violations": "", "constraints_passed": "1",
            "constraints_total": "1", "citations_covered": "0", "citations_required": "0", "tool_calls": "0"}
    rows = [{**base, "persona": "P01", "llm_calls": "1", "cache_hits": "0", "tokens_in": "700", "tokens_out": "300",
             "seconds": "8"},
            {**base, "persona": "P02", "llm_calls": "0", "cache_hits": "1", "tokens_in": "0", "tokens_out": "0",
             "seconds": "1"}]
    a = aggregate(rows)["chatbot"]
    assert a["calls"] == 1.0            # both runs made one call
    assert a["tokens"] == 1000          # the cached run does not halve the token cost
    assert a["seconds"] == 8 and a["fresh"] == 1
