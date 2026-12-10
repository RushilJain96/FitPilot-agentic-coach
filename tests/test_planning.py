"""Task-graph validator and dispatcher: the code that keeps the Planner LLM's plans safe."""
import pytest

from fitpilot.core.state import PlanPatch, Task, TaskProposal
from fitpilot.planning import tasks as tg


def patch(*types, after=None):
    return PlanPatch(goal_summary="g", rationale="r",
                     add=[TaskProposal(type=t, reason="x", after=(after or {}).get(t, [])) for t in types])


def by_type(tasks, ttype):
    return [t for t in tasks if t.type == ttype]


def test_design_alone_gets_screen_review_and_approval():
    """An LLM that only asks for a design still gets intake, screening, review and approval."""
    res = tg.apply_patch([], patch("design_program"))
    types = [t.type for t in res.tasks]
    for needed in ("gather_requirements", "screen_readiness", "review_plan", "approve_plan"):
        assert needed in types
    design = by_type(res.tasks, "design_program")[0]
    review = by_type(res.tasks, "review_plan")[0]
    approval = by_type(res.tasks, "approve_plan")[0]
    assert by_type(res.tasks, "screen_readiness")[0].id in design.depends_on
    assert design.id in review.depends_on and review.id in approval.depends_on
    assert any("inserted" in n for n in res.notes)


def test_unavailable_and_unknown_types_are_dropped(monkeypatch):
    from dataclasses import replace

    monkeypatch.setitem(tg.CATALOG, "plan_nutrition", replace(tg.CATALOG["plan_nutrition"], available=False))
    res = tg.apply_patch([], patch("gather_requirements", "plan_nutrition"))
    assert not by_type(res.tasks, "plan_nutrition")
    assert any("not available" in n for n in res.notes)


def test_nutrition_waits_for_program_and_shares_one_review():
    res = tg.apply_patch([], patch("gather_requirements", "design_program", "plan_nutrition"))
    design, nutrition = by_type(res.tasks, "design_program")[0], by_type(res.tasks, "plan_nutrition")[0]
    review = by_type(res.tasks, "review_plan")[0]
    assert design.id in nutrition.depends_on                       # I4: needs the training load
    assert {design.id, nutrition.id} <= set(review.depends_on)     # I2: one review covers both


def test_dispatch_order_follows_dependencies_and_priority():
    tasks = tg.apply_patch([], patch("gather_requirements", "screen_readiness", "design_program")).tasks
    order = []
    while (t := tg.next_ready(tasks)) is not None:
        order.append(t.type)
        tasks = tg.set_status(tasks, t.id, "done")
    assert order == ["gather_requirements", "screen_readiness", "design_program", "review_plan", "approve_plan"]


def test_revision_moves_approval_behind_new_review():
    tasks = tg.apply_patch([], patch("gather_requirements", "screen_readiness", "design_program")).tasks
    for t in list(tasks):
        if t.type != "approve_plan":
            tasks = tg.set_status(tasks, t.id, "done")
    res = tg.apply_patch(tasks, patch("revise_program"), triggered_by="safety_reviewer")
    approval = [t for t in res.tasks if t.type == "approve_plan" and t.status == "pending"][0]
    new_review = by_type(res.tasks, "review_plan")[-1]
    assert approval.depends_on == [new_review.id]
    assert tg.next_ready(res.tasks).type == "revise_program"


def test_profile_change_is_rescreened_before_redesign():
    done = [Task(id="screen_readiness#1", type="screen_readiness", owner="safety_reviewer", status="done")]
    res = tg.apply_patch(done, patch("gather_requirements", "revise_program"), triggered_by="user")
    gather = by_type(res.tasks, "gather_requirements")[0]
    screen = by_type(res.tasks, "screen_readiness")[-1]
    revise = by_type(res.tasks, "revise_program")[0]
    assert screen.id != "screen_readiness#1" and gather.id in screen.depends_on
    assert screen.id in revise.depends_on


def test_blocked_tasks_detected():
    tasks = [Task(id="a", type="gather_requirements", owner="intake", status="failed"),
             Task(id="b", type="screen_readiness", owner="safety_reviewer", depends_on=["a"])]
    assert [t.id for t in tg.blocked(tasks)] == ["b"]
    assert tg.next_ready(tasks) is None


def test_cycle_rejected():
    tasks = [Task(id="x", type="review_plan", owner="safety_reviewer", depends_on=["y"]),
             Task(id="y", type="design_program", owner="program_designer", depends_on=["x"])]
    with pytest.raises(ValueError):
        tg._check_acyclic(tasks)


def test_pain_mentioned_at_onboarding_is_not_a_pain_screen():
    # found live on Groq: "my shoulder hurts when I press overhead" made the Planner add screen_pain after
    # screen_readiness; I6 puts screen_pain first, so the patch had a cycle and onboarding stopped (D63)
    p = PlanPatch(goal_summary="build muscle", rationale="", add=[
        TaskProposal(type="gather_requirements", reason="r"),
        TaskProposal(type="screen_readiness", reason="r", after=["gather_requirements"]),
        TaskProposal(type="screen_pain", reason="shoulder pain", after=["screen_readiness"]),
        TaskProposal(type="design_program", reason="r", after=["screen_pain"])])
    res = tg.apply_patch([], p, triggered_by="goal")
    types = [t.type for t in res.tasks]
    assert "screen_pain" not in types
    assert {"gather_requirements", "screen_readiness", "design_program"} <= set(types)
    assert any("dropped screen_pain" in n for n in res.notes)
    # a real pain report is still screened first
    event = tg.apply_patch(res.tasks, PlanPatch(goal_summary="", rationale="", add=[
        TaskProposal(type="screen_pain", reason="knee"), TaskProposal(type="adapt_program", reason="r")]),
        triggered_by="event:pain_report")
    pain = next(t for t in event.added if t.type == "screen_pain")
    assert all(pain.id in t.depends_on for t in event.added if t is not pain)


def test_rejected_onboarding_patch_falls_back_to_the_standard_plan(monkeypatch):
    # a rejected patch at onboarding must not end the run with no work (D63)
    from fitpilot.agents import planner
    from fitpilot.core.trace import Tracer
    real = tg.apply_patch
    calls = []

    def first_call_has_a_cycle(tasks, patch, triggered_by="goal"):
        calls.append(patch)
        if len(calls) == 1:
            raise ValueError("task graph has a cycle at screen_readiness#1")
        return real(tasks, patch, triggered_by)

    monkeypatch.setattr(tg, "apply_patch", first_call_has_a_cycle)
    bad = PlanPatch(goal_summary="", rationale="", add=[TaskProposal(type="gather_requirements", reason="r")])
    tasks, _ = planner._apply([], bad, [], Tracer("planner"), "I want to build muscle", "goal", [])
    assert [t.type for t in tasks][:1] == ["gather_requirements"] and len(calls) == 2
