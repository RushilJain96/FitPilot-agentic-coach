"""Offline stand-in for the LLM (LLM_PROVIDER=fake, and all graph tests).

It is deliberately simple (regex and the code fallbacks) and is NOT the intelligence of the
system; it exists so the whole agent loop can run deterministically without an API key or
quota. Real runs use Gemini or Groq.
"""
from __future__ import annotations

import json
import re
import uuid

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from fitpilot.core.state import (Injury, PlanPatch, ProfileExtraction, ProgramDraft, ReviewExplanation,
                                 TaskProposal, UserProfile)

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
    amb = ["how many days per week exactly"] if "few times" in t and "days_per_week" not in d else []
    confirms = bool(re.match(r"\s*(yes|correct|looks good|that's right)", t)) and len(t) < 60
    return ProfileExtraction(**d, ambiguities=amb, confirms_summary=confirms)


def _plan(text: str) -> PlanPatch:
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
    add.append(TaskProposal(type="revise_program", reason=f"apply user feedback: {user_text[:60]}"))
    return PlanPatch(goal_summary="", add=add, rationale="Revise the plan to the user's feedback.")


def _designer_tools(messages, tools) -> AIMessage:
    if any(isinstance(m, ToolMessage) for m in messages):
        return AIMessage(content="I have what I need.")
    from fitpilot.agents.designer import candidate_splits

    profile = _profile_from(messages)
    patterns = sorted({slot.split(":")[1] for s in candidate_splits(profile)[0]["sessions"] for slot in s["slots"]})
    calls = [{"name": "exercise_search", "args": {"pattern": p}, "id": uuid.uuid4().hex[:8], "type": "tool_call"}
             for p in patterns]
    return AIMessage(content="", tool_calls=calls)


def _profile_from(messages) -> UserProfile:
    text = _human_text(messages)
    raw = _section(text, "User profile: ").split("\n")[0]
    return UserProfile.model_validate(json.loads(raw))


def default_responder(agent: str, kind: str, messages, schema_or_tools):
    text = _human_text(messages)
    if kind == "tools":
        if agent == "program_designer":
            return _designer_tools(messages, schema_or_tools)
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
        return draft
    if schema is ReviewExplanation:
        lines = [ln[2:] for ln in _section(text, "rule engine:").splitlines() if ln.startswith("- ")]
        return ReviewExplanation(summary="The draft breaks: " + "; ".join(lines), guidance=lines)
    # smoke-test and any other schema: fill required fields with simple values
    return schema.model_validate({name: ("ok" if f.annotation is str else 4)
                                  for name, f in schema.model_fields.items() if f.is_required()})
