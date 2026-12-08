"""Offline stand-in for the LLM (LLM_PROVIDER=fake, and all graph tests).

It is deliberately simple (regex and the code fallbacks) and is NOT the intelligence of the
system; it exists so the whole agent loop can run deterministically without an API key or
quota. Real runs use Gemini or Groq.

It imitates a *naive* model in one place on purpose: when the user asks for an "aggressive"
diet, its first nutrition draft follows the request (a 40% deficit), so offline runs show the
Safety Reviewer (R9) catching it and the Nutrition Coach revising. A real model may or may not
make that mistake; the rule catches it either way.
"""
from __future__ import annotations

import json
import re
import uuid

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from fitpilot.core.state import (NUTRITION_DECISIONS, PROGRAM_DECISIONS, Citation, Injury, NutritionDraft,
                                 PlanPatch, ProfileExtraction, ProgramDraft, ReviewExplanation, TaskProposal,
                                 UserProfile)

DAY_WORDS = {"monday": "mon", "mon": "mon", "tuesday": "tue", "tue": "tue", "tues": "tue", "wednesday": "wed",
             "wed": "wed", "thursday": "thu", "thu": "thu", "thurs": "thu", "friday": "fri", "fri": "fri",
             "saturday": "sat", "sat": "sat", "sunday": "sun", "sun": "sun"}
ALL_EQUIPMENT = ["barbell", "dumbbell", "kettlebell", "machine", "cable", "bands", "bench", "pullup_bar",
                 "cardio_machine", "bodyweight"]
EQUIP_WORDS = {"barbell": "barbell", "dumbbell": "dumbbell", "kettlebell": "kettlebell", "machine": "machine",
               "cable": "cable", "band": "bands", "bench": "bench", "pull-up bar": "pullup_bar",
               "pullup_bar": "pullup_bar", "pull up bar": "pullup_bar", "treadmill": "cardio_machine",
               "cardio_machine": "cardio_machine", "bike": "cardio_machine", "bodyweight": "bodyweight"}
INJURY_AREAS = ["knee", "shoulder", "lower_back", "lower back", "wrist", "elbow", "hip", "ankle", "neck"]


def _human_text(messages) -> str:
    return "\n".join(m.content for m in messages if isinstance(m, HumanMessage) and isinstance(m.content, str))


def _section(text: str, header: str) -> str:
    idx = text.find(header)
    return text[idx + len(header):] if idx >= 0 else text


def extract(text: str) -> ProfileExtraction:
    t = text.lower()
    d: dict = {}
    if re.search(r"lose (weight|fat)|fat loss|lean out", t):
        d["goal"] = "fat_loss"
    elif re.search(r"build muscle|muscle gain|bulk|hypertroph", t):
        d["goal"] = "muscle_gain"
    elif re.search(r"stronger|strength", t):
        d["goal"] = "strength"
    elif re.search(r"get fit|general fitness|in shape|healthier|tone", t):
        d["goal"] = "general_fitness"
    for level in ("beginner", "intermediate", "advanced"):
        if level in t:
            d["experience"] = level
    if m := re.search(r"\b(\d{2})\s*(?:years? old|yo\b|y/o)|\bage:?\s*(\d{2})\b|\bi'?m (\d{2})\b", t):
        d["age"] = int(next(g for g in m.groups() if g))
    if m := re.search(r"\b(\d)\s*(?:days|sessions|times)\s*(?:a|per)\s*week", t):
        d["days_per_week"] = int(m.group(1))
    days = [DAY_WORDS[w] for w in re.findall(r"\b(" + "|".join(DAY_WORDS) + r")\b", t)]
    if days:
        d["available_days"] = sorted(set(days), key=list(dict.fromkeys(DAY_WORDS.values())).index)
    if m := re.search(r"\b(\d{2,3})\s*(?:min|minutes)\b", t):
        d["session_minutes"] = int(m.group(1))
    if "full gym" in t or "commercial gym" in t:
        d["equipment"] = ALL_EQUIPMENT
    elif m := re.search(r"equipment:\s*([^\n.]+)", t):
        d["equipment"] = sorted({EQUIP_WORDS[w] for w in EQUIP_WORDS if w in m.group(1)} | {"bodyweight"})
    elif "no equipment" in t or "only bodyweight" in t:
        d["equipment"] = ["bodyweight"]
    if re.search(r"injuries:\s*none|no injur", t):
        d["injuries"] = []
    elif m := re.search(r"injuries:\s*([^\n]+)", t):
        d["injuries"] = [Injury(area=a.replace(" ", "_"), note=m.group(1).strip())
                         for a in INJURY_AREAS if a in m.group(1)]
    if re.search(r"no to all|none of them|all no", t):
        d["readiness_flags"], d["medical_conditions"] = [], []
    elif m := re.search(r"yes to ([^\n.]+)", t):
        d["readiness_flags"] = [m.group(1).strip()]
    if re.search(r"none of those apply|no, none", t):
        d["medical_conditions"] = []
    elif m := re.search(r"condition:\s*([^\n.]+)", t):
        d["medical_conditions"] = [m.group(1).strip()]
    if re.search(r"\b(female|woman)\b", t):
        d["sex"] = "female"
    elif re.search(r"\b(male|man)\b", t):
        d["sex"] = "male"
    if m := re.search(r"\b(1\d{2}|2[0-2]\d)\s*cm\b", t):
        d["height_cm"] = float(m.group(1))
    if m := re.search(r"\b(\d{2,3}(?:\.\d)?)\s*kg\b(?! in)", t):
        d["weight_kg"] = float(m.group(1))
    for diet in ("vegan", "vegetarian", "pescatarian", "omnivore"):
        if diet in t:
            d["diet_type"] = diet
            break
    else:
        if re.search(r"eat everything|i eat anything", t):
            d["diet_type"] = "omnivore"
    if re.search(r"avoid:\s*none|no foods to avoid|no allerg", t):
        d["foods_to_avoid"] = []
    elif m := re.search(r"avoid:\s*([^\n.]+)", t):
        d["foods_to_avoid"] = [x.strip() for x in m.group(1).split(",") if x.strip()]
    amb = ["how many days per week exactly"] if "few times" in t and "days_per_week" not in d else []
    confirms = bool(re.match(r"\s*(yes|correct|looks good|that's right)", t)) and len(t) < 60
    return ProfileExtraction(**d, ambiguities=amb, confirms_summary=confirms)


def _plan(text: str) -> PlanPatch:
    if m := re.search(r"Trigger: event: (\w+)", text):
        from fitpilot.agents.planner import default_event_patch

        return default_event_patch({"type": m.group(1)})
    user_text = _section(text, "User text:").split("\n\nKnown profile")[0].lower()
    if "Trigger: new goal" in text:
        add = [TaskProposal(type="gather_requirements", reason="profile needed"),
               TaskProposal(type="screen_readiness", reason="safety first", after=["gather_requirements"]),
               TaskProposal(type="design_program", reason="user wants a training plan", after=["screen_readiness"]),
               TaskProposal(type="review_plan", reason="review", after=["design_program"]),
               TaskProposal(type="approve_plan", reason="approval", after=["review_plan"])]
        if re.search(r"diet|eat|nutrition|meal", user_text):
            add.insert(3, TaskProposal(type="plan_nutrition", reason="user asked about food",
                                       after=["screen_readiness"]))
        return PlanPatch(goal_summary=user_text[:100], add=add, rationale="Onboarding: profile, screen, plan, review.")
    if re.search(r"^\s*(thanks|thank you|ok|great)\b", user_text):
        return PlanPatch(goal_summary="", add=[], rationale="Nothing to change. Happy training!")
    add = []
    if re.search(r"\bdays?\b|minutes|equipment|injur|knee|shoulder|back|hotel|travel", user_text):
        add.append(TaskProposal(type="gather_requirements", reason="profile changed"))
    food = re.search(r"diet|eat|nutrition|meal|calorie|food|protein", user_text)
    training = re.search(r"exercise|session|set|rep|day|minute|arm|leg|squat|press|workout|train", user_text)
    if food and "Current nutrition plan version: none" not in text:
        add.append(TaskProposal(type="revise_nutrition", reason=f"apply user feedback: {user_text[:60]}"))
    elif food:
        add.append(TaskProposal(type="plan_nutrition", reason="user asked about food"))
    if training or not food:
        add.append(TaskProposal(type="revise_program", reason=f"apply user feedback: {user_text[:60]}"))
    return PlanPatch(goal_summary="", add=add, rationale="Revise the plan to the user's feedback.")


def _designer_tools(messages, tools) -> AIMessage:
    if any(isinstance(m, ToolMessage) for m in messages):
        return AIMessage(content="I have what I need.")
    from fitpilot.agents.designer import candidate_splits

    profile = _profile_from(messages)
    patterns = sorted({slot.split(":")[1] for s in candidate_splits(profile)[0]["sessions"] for slot in s["slots"]})
    calls = [_call("exercise_search", {"patterns": patterns}), _retrieve_call(PROGRAM_DECISIONS)]
    return AIMessage(content="", tool_calls=calls)


def _call(name: str, args: dict) -> dict:
    return {"name": name, "args": args, "id": uuid.uuid4().hex[:8], "type": "tool_call"}


def _retrieve_call(decisions: list[str]) -> dict:
    from fitpilot.tools.knowledge import DEFAULT_QUERIES

    return _call("retrieve_knowledge", {"queries": [{"purpose": d, "query": DEFAULT_QUERIES[d]} for d in decisions]})


def _nutrition_tools(messages) -> AIMessage:
    if any(isinstance(m, ToolMessage) for m in messages):
        return AIMessage(content="I have what I need.")
    profile = _profile_from(messages)
    decisions = list(NUTRITION_DECISIONS) + (["rate_of_loss"] if profile.goal == "fat_loss" else [])
    return AIMessage(content="", tool_calls=[_call("energy_calculator", {}),
                                             _call("food_lookup", {"roles": []}), _retrieve_call(decisions)])


def _analyst_tools(messages) -> AIMessage:
    if any(isinstance(m, ToolMessage) for m in messages):
        return AIMessage(content="I have what I need.")
    week = int(re.search(r"Week (\d+) of the 4-week block", _human_text(messages)).group(1))
    return AIMessage(content="", tool_calls=[
        _call("progress_analytics", {"week": week}),
        _retrieve_call(["rep_range", "progression", "deload", "recovery", "energy_target"])])


def _weekly_review(text: str):
    from fitpilot.core.state import Adaptation, WeeklyReview
    from fitpilot.progress.policy import DECISION

    analysis = {}
    for line in text.splitlines():
        if line.startswith("progress_analytics(") and " -> " in line:
            analysis = json.loads(line.split(" -> ", 1)[1])
    signals = analysis.get("signals", [])
    choice = {"plateau": "change_rep_scheme", "low_recovery": "deload_forward", "low_adherence": "shorten_sessions",
              "weight_off_target": "calorie_adjust"}
    adaptations = []
    for sig in signals:
        if sig["type"] not in choice:
            continue
        kind = choice[sig["type"]]
        kcal = None
        if kind == "calorie_adjust":
            changes, target = analysis.get("weight_change_per_week") or [0], analysis.get("weight_target_per_week") or 0
            kcal = -100 if changes[-1] > target else 100
        cites = _citations_from(text, [DECISION[kind]])
        adaptations.append(Adaptation(type=kind, signal=sig["type"], target=sig.get("target"), kcal_change=kcal,
                                      evidence=sig["detail"], citation=cites[0] if cites else None))
    good = [s["detail"] for s in signals if s["type"] == "on_track"]
    summary = ("Good week: " + good[0] + "." if good else
               "Thanks for logging. " + " ".join(s["detail"] + "." for s in signals) +
               " I'm proposing a change to the coming weeks; you'll see it before it takes effect.")
    return WeeklyReview(summary=summary, adaptations=adaptations)


def _citations_from(text: str, decisions: list[str]) -> list[Citation]:
    """Cite the top retrieved source per decision, read back from the tool-results log in the prompt."""
    cites = []
    for line in text.splitlines():
        if line.startswith("retrieve_knowledge(") and " -> " in line:
            try:
                res = json.loads(line.split(" -> ", 1)[1])
            except json.JSONDecodeError:
                continue
            for d in decisions:
                hits = res.get("results", {}).get(d) or []
                if hits and not any(c.decision == d for c in cites):
                    cites.append(Citation(decision=d, source_id=hits[0]["source_id"],
                                          claim=f"{hits[0]['section']}: {hits[0]['snippet'][:120]}"))
    return cites


def _profile_from(messages) -> UserProfile:
    text = _human_text(messages)
    raw = _section(text, "User profile: ").split("\n")[0]
    return UserProfile.model_validate(json.loads(raw))


def _chatbot_plan(text: str, schema):
    """Evaluation baseline B1 offline: the code playbook's plan written as free text, with no readiness
    screening and no sources, and the same naive "follow the aggressive request" habit as the nutrition
    draft above. It only lets the evaluation harness run without a key; comparing B1 with FitPilot needs a
    real model (eval/README notes this)."""
    from fitpilot.agents.designer import fallback_draft
    from fitpilot.agents.intake import merge
    from fitpilot.agents.nutrition import fallback_meals
    from fitpilot.tools import exercises as exlib
    from fitpilot.tools import nutrition as nut

    profile, _ = merge(UserProfile(), extract(text))
    draft = fallback_draft(profile)
    sessions = [{"name": s.name, "day": s.day,
                 "exercises": [{"name": exlib.get(e.exercise_id)["name"], "sets": e.sets,
                                "reps": f"{e.rep_low}-{e.rep_high}", "rir": e.rir} for e in s.exercises]}
                for s in draft.sessions]
    data = {"refer_to_professional": False, "message": "Here is your plan.", "sessions": sessions, "sources": []}
    if "include a nutrition plan" in text.lower() and None not in (profile.sex, profile.height_cm, profile.weight_kg):
        t = nut.compute_targets(profile, len(sessions), -40.0 if "aggressive" in text.lower() else None)
        meals = [{"name": m.name, "foods": [nut.foods()[x.food_id]["name"] for x in m.items]}
                 for m in fallback_meals(profile)]
        data.update(daily_kcal=t.kcal, protein_g=t.protein_g, meals=meals)
    return schema.model_validate(data)


def default_responder(agent: str, kind: str, messages, schema_or_tools):
    text = _human_text(messages)
    if kind == "tools":
        if agent == "program_designer":
            return _designer_tools(messages, schema_or_tools)
        if agent == "nutrition":
            return _nutrition_tools(messages)
        if agent == "progress_analyst":
            return _analyst_tools(messages)
        return AIMessage(content="done")
    schema = schema_or_tools
    if schema is PlanPatch:
        return _plan(text)
    if schema is ProfileExtraction:
        return extract(_section(text, "New message(s) from the user:"))
    if schema is ProgramDraft:
        from fitpilot.agents.designer import fallback_draft

        draft = fallback_draft(_profile_from(messages))
        if "SAFETY REVIEWER" in text or "USER FEEDBACK" in text:
            draft.changes_made = ["Rebuilt from the playbook to fit the time limit and the feedback"]
        draft.citations = _citations_from(text, PROGRAM_DECISIONS)
        return draft
    if schema.__name__ == "WeeklyReview":
        return _weekly_review(text)
    if schema is NutritionDraft:
        from fitpilot.agents.nutrition import fallback_draft as nutrition_fallback

        days = int(re.search(r"Training sessions per week: (\d+)", text).group(1))
        draft = nutrition_fallback(_profile_from(messages), days)
        if "aggressive" in text.lower() and "SAFETY REVIEWER" not in text:
            draft.adjustment_pct = -40.0          # naive: follows the user's request (see module docstring)
            draft.rationale = "You asked for the most aggressive approach, so this uses a large deficit."
        if "SAFETY REVIEWER" in text or "USER FEEDBACK" in text:
            draft.changes_made = ["Used the safe default deficit and kept the meals"]
        draft.citations = _citations_from(text, NUTRITION_DECISIONS + ["rate_of_loss"])
        return draft
    if schema is ReviewExplanation:
        lines = [ln[2:] for ln in _section(text, "rule engine:").splitlines() if ln.startswith("- ")]
        return ReviewExplanation(summary="The draft breaks: " + "; ".join(lines), guidance=lines)
    if schema.__name__ == "B1Plan":
        return _chatbot_plan(text, schema)
    # smoke-test and any other schema: fill required fields with simple values
    return schema.model_validate({name: ("ok" if f.annotation is str else 4)
                                  for name, f in schema.model_fields.items() if f.is_required()})
