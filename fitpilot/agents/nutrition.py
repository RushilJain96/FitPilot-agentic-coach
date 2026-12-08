"""Nutrition Coach agent.

The LLM decides the size of the deficit or surplus, the protein level and the foods of an
example day, using three tools: energy_calculator (Mifflin-St Jeor, limits), food_lookup
(diet-filtered foods) and retrieve_knowledge (evidence to cite). Code then computes the targets,
scales the portions to hit them and builds the grocery list (DECISIONS D33). The Safety Reviewer
checks the result with R8, R9, R11 and R12.

Collaboration: the Program Designer sends a ``training_load`` message (sessions per week, minutes)
that sets the activity factor; if the profile lacks body data, this agent re-plans by adding a
``gather_requirements`` task instead of guessing.
"""
from __future__ import annotations

import json

from fitpilot.agents.base import mark_read, run_tool_loop, system_prompt, unread
from fitpilot.core.llm import LLMError, get_llm
from fitpilot.core.state import (NUTRITION_DECISIONS, ChatMsg, FitState, Meal, MealItem, NutritionDraft,
                                 NutritionPlan, PlanPatch, TaskProposal, UserProfile)
from fitpilot.core.trace import Tracer, short
from fitpilot.planning import tasks as tg
from fitpilot.tools import knowledge as kb
from fitpilot.tools import nutrition as nut

TEMPLATES = {
    "omnivore": [("Breakfast", [("oats", 60), ("greek_yogurt", 150), ("berries", 100)]),
                 ("Lunch", [("chicken_breast", 150), ("white_rice", 150), ("mixed_veg", 150), ("olive_oil", 10)]),
                 ("Snack", [("cottage_cheese", 150), ("apple", 150)]),
                 ("Dinner", [("salmon", 150), ("potato", 250), ("broccoli", 150)])],
    "pescatarian": [("Breakfast", [("oats", 60), ("greek_yogurt", 150), ("berries", 100)]),
                    ("Lunch", [("tuna_canned", 120), ("wholemeal_bread", 80), ("salad_leaves", 80), ("olive_oil", 10)]),
                    ("Snack", [("cottage_cheese", 150), ("apple", 150)]),
                    ("Dinner", [("salmon", 150), ("potato", 250), ("broccoli", 150)])],
    "vegetarian": [("Breakfast", [("oats", 60), ("greek_yogurt", 150), ("berries", 100)]),
                   ("Lunch", [("lentils", 200), ("brown_rice", 150), ("spinach", 80), ("olive_oil", 10)]),
                   ("Snack", [("cottage_cheese", 150), ("apple", 150)]),
                   ("Dinner", [("tofu", 200), ("quinoa", 150), ("broccoli", 150)])],
    "vegan": [("Breakfast", [("oats", 60), ("soy_milk", 250), ("berries", 100), ("pea_protein", 30)]),
              ("Lunch", [("lentils", 200), ("brown_rice", 150), ("spinach", 80), ("olive_oil", 10)]),
              ("Snack", [("hummus", 60), ("carrots", 100), ("edamame", 100)]),
              ("Dinner", [("tofu", 200), ("quinoa", 150), ("broccoli", 150)])],
}


def fallback_meals(p: UserProfile) -> list[Meal]:
    """Diet template; any food the user avoids is swapped for an allowed food of the same group."""
    meals = []
    for name, items in TEMPLATES[p.diet_type or "omnivore"]:
        used, out = {f for f, _ in items}, []
        for fid, g in items:
            if not nut.food_allowed(nut.foods()[fid], p)[0]:
                role = nut.foods()[fid]["role"]
                alt = next((f["id"] for f in nut.foods().values() if f["role"] == role and f["id"] not in used
                            and nut.food_allowed(f, p)[0]), None)
                if alt is None:
                    continue
                used.add(alt)
                fid = alt
            out.append(MealItem(food_id=fid, grams=g))
        meals.append(Meal(name=name, items=out))
    return meals


def fallback_draft(p: UserProfile, training_days: int) -> NutritionDraft:
    t = nut.safe_targets(p, training_days)
    return NutritionDraft(adjustment_pct=t.adjustment_pct, protein_g_per_kg=t.protein_g_per_kg,
                          rationale="Default targets for your goal within FitPilot's safety limits.",
                          meals=fallback_meals(p),
                          tips=["Weigh yourself 2-3 times a week and adjust after 2-3 weeks of data.",
                                "Spread protein over your meals."])


def _training_days(state: FitState, loads: list, p: UserProfile) -> tuple[int, str]:
    if loads:
        return int(loads[-1].payload["training_days"]), "Program Designer's training_load message"
    program = state.get("program")
    if program is not None:
        return len(program.sessions), "current program"
    return int(p.days_per_week or 3), "profile (no program yet)"


def _context(state: FitState, p: UserProfile, days: int, days_src: str, feedback: list,
             current: NutritionPlan | None) -> str:
    user_words = [m.text for m in state.get("chat") or [] if m.role == "user"][-3:]
    parts = [f"User profile: {p.model_dump_json(exclude_none=True)}",
             f"User's goal: {state.get('goal_summary') or p.goal}",
             f"What the user said recently: {json.dumps(user_words)}",
             f"Training sessions per week: {days} (from {days_src})",
             f"Decisions you must support with citations: {', '.join(NUTRITION_DECISIONS)}."]
    if current is not None:
        cur = {"adjustment_pct": current.targets.adjustment_pct, "protein_g_per_kg": current.targets.protein_g_per_kg,
               "meals": [{"name": m.name, "items": [{"food_id": x.food_id, "grams": x.grams} for x in m.items]}
                         for m in current.meals]}
        parts.append(f"CURRENT NUTRITION PLAN (version {current.version}) to revise:\n{json.dumps(cur)}")
    for m in feedback:
        if m.kind == "revise_request":
            parts.append(f"SAFETY REVIEWER revise request: {m.text}\nViolations: "
                         f"{json.dumps((m.payload or {}).get('violations', []))}")
        else:
            parts.append(f"USER FEEDBACK to apply: {m.text}")
    return "\n\n".join(parts)


def _need_profile(state: FitState, tasks, task, missing: list[str], T: Tracer, inbox) -> dict:
    """Re-plan: body data is missing, so ask Intake first instead of guessing (DECISIONS D34)."""
    T("decision", f"cannot size energy needs without {missing}; adding gather_requirements first")
    patch = PlanPatch(goal_summary="", rationale="nutrition needs body data",
                      add=[TaskProposal(type="gather_requirements", reason=f"nutrition needs {', '.join(missing)}")])
    res = tg.apply_patch(tasks, patch, triggered_by="nutrition")
    tasks = res.tasks
    for note in res.notes:
        T("validator", note)
    gather = next(t for t in res.added if t.type == "gather_requirements")
    screen = next((t for t in res.added if t.type == "screen_readiness"), gather)
    tasks = [t.model_copy(update={"depends_on": t.depends_on + [screen.id], "status": "pending"})
             if t.id == task.id else t for t in tasks]
    return {"tasks": tasks, "inbox": inbox, "trace": T.events}


def adapt_nutrition(state: FitState, T: Tracer, tasks, task) -> dict:
    """Apply a calorie adjustment from the Progress Analyst (code; R8/R9 still review it)."""
    from fitpilot.core.state import Citation
    from fitpilot.progress import adapt

    p: UserProfile = state["profile"]
    msgs = unread(state, "nutrition", {"adaptation_proposal"})
    inbox = mark_read(list(state.get("inbox") or []), {m.id for m in msgs})
    plan: NutritionPlan = state["nutrition"]
    history = list(state.get("nutrition_history") or [])
    new = None
    for m in msgs:
        for a in (m.payload or {}).get("adaptations", []):
            if a["type"] == "calorie_adjust" and a.get("kcal_change"):
                new = adapt.adjust_calories(new or plan, p, int(a["kcal_change"]), len(history) + 1)
                if a.get("citation"):
                    new.citations = list(new.citations) + [Citation(**a["citation"])]
                new.retrieved_ids = sorted(set(new.retrieved_ids) | set((m.payload or {}).get("retrieved_ids", [])))
                new.reason = f"{a['signal']}: {a['evidence']}"
    if new is None:
        T("decision", "no calorie change requested")
        return {"inbox": inbox, "trace": T.events, "tasks": tg.set_status(tasks, task.id, "done", "no change")}
    T("decision", f"nutrition v{new.version}: {new.diff[0]}", {"diff": new.diff})
    return {"nutrition": new, "nutrition_history": history + [new], "inbox": inbox, "trace": T.events,
            "tasks": tg.set_status(tasks, task.id, "done", f"nutrition v{new.version}")}


def nutrition_node(state: FitState) -> dict:
    T = Tracer("nutrition")
    tasks = list(state["tasks"])
    task = tg.get(tasks, state.get("current_task"))
    if task.type == "adapt_nutrition":
        return adapt_nutrition(state, T, tasks, task)
    p: UserProfile = state["profile"]
    msgs = unread(state, "nutrition", {"training_load", "revise_request", "user_feedback"})
    inbox = mark_read(list(state.get("inbox") or []), {m.id for m in msgs})
    loads = [m for m in msgs if m.kind == "training_load"]
    feedback = [m for m in msgs if m.kind != "training_load"]
    for m in msgs:
        T("info", f"reading {m.kind} from {m.sender}: {short(m.text, 120)}")

    missing = [f for f in nut.NUTRITION_PROFILE_FIELDS if getattr(p, f) is None]
    if missing:
        return _need_profile(state, tasks, task, missing, T, inbox)

    days, days_src = _training_days(state, loads, p)
    history = list(state.get("nutrition_history") or [])
    current = state.get("nutrition") if task.type == "revise_nutrition" else None
    kb_log: list[dict] = []
    tools = [nut.make_energy_calculator_tool(p, days), nut.make_food_lookup_tool(p),
             kb.make_retrieve_knowledge_tool(kb_log)]
    degraded = False
    try:
        draft = run_tool_loop(get_llm(), "nutrition", system_prompt("nutrition"),
                              _context(state, p, days, days_src, feedback, current), tools, NutritionDraft, T)
        T("llm", f"draft: adjustment {draft.adjustment_pct:+.0f}%, protein {draft.protein_g_per_kg} g/kg, "
                 f"{len(draft.meals)} meals; {short(draft.rationale, 120)}")
    except LLMError as exc:
        T("error", f"nutrition LLM failed ({short(str(exc), 100)}); using the code fallback", {"error": str(exc)[:800]})
        draft, degraded = fallback_draft(p, days), True
        draft.citations = kb.fallback_citations(NUTRITION_DECISIONS, kb_log)

    targets = nut.compute_targets(p, days, draft.adjustment_pct, draft.protein_g_per_kg)
    meals, totals, notes = nut.build_meals(draft.meals, targets, p)
    for n in notes:
        T("validator", n)
    if not meals:
        T("validator", "no usable foods in the draft; using the diet template")
        meals, totals, _ = nut.build_meals(fallback_meals(p), targets, p)
    version = len(history) + 1
    plan = NutritionPlan(version=version, targets=targets, rationale=draft.rationale, meals=meals, day_totals=totals,
                         grocery_list=nut.grocery_list(meals), tips=draft.tips, changes_made=draft.changes_made,
                         citations=draft.citations, retrieved_ids=kb.retrieved_ids(kb_log),
                         retrieval_error=kb.retrieval_error(kb_log), training_days=days,
                         degraded=degraded)
    T("decision", f"nutrition v{version} ({'fallback' if degraded else 'LLM'}): {targets.kcal} kcal "
                  f"({targets.adjustment_pct:+.0f}% of {targets.tdee}), protein {targets.protein_g} g; example day "
                  f"{totals['kcal']:.0f} kcal / {totals['protein_g']:.0f} g protein",
      {"targets": targets.model_dump(), "day_totals": totals})
    warnings = nut.target_warnings(targets, p)
    if warnings:
        T("info", f"calculator warnings left in the draft (the reviewer will decide): {warnings}")
    chat = []
    if degraded:
        chat.append(ChatMsg(role="assistant", agent="nutrition",
                            text="The language model was unavailable, so this nutrition plan uses FitPilot's default "
                                 "template."))
    return {"nutrition": plan, "nutrition_history": history + [plan], "inbox": inbox, "chat": chat,
            "tasks": tg.set_status(tasks, task.id, "done", f"nutrition v{version}"), "trace": T.events}
