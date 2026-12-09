"""Intake agent: requirement understanding.

The LLM *understands* free text (extracts fields and spots ambiguity). Code *decides* what is
still missing or conflicting (see DECISIONS D06), and builds one grouped follow-up question.
Which fields are required depends on the task graph: nutrition fields are only asked for when
the Planner has planned a nutrition task.
"""
from __future__ import annotations

import re

from fitpilot.agents.base import mark_read, structured_call, system_prompt, unread
from fitpilot.core.config import safety_rules, settings
from fitpilot.core.llm import LLMError, get_llm
from fitpilot.core.state import (ChatMsg, Conflict, FitState, IntakeState, Pending, ProfileExtraction, Task,
                                 UserProfile)
from fitpilot.core.trace import Tracer, short
from fitpilot.planning import tasks as tg
from fitpilot.safety.rules import scope_keywords

TRAINING_FIELDS = ["goal", "experience", "age", "days_per_week", "available_days", "session_minutes",
                   "equipment", "injuries", "readiness_flags"]
NUTRITION_FIELDS = ["sex", "height_cm", "weight_kg", "diet_type", "foods_to_avoid"]

FIELD_QUESTIONS = {
    "goal": "What is your main goal: lose fat, build muscle, get stronger, or general fitness?",
    "experience": "How much training experience do you have (beginner, intermediate, advanced)?",
    "age": "How old are you?",
    "days_per_week": "How many days per week do you want to train?",
    "available_days": "Which days of the week are you free to train?",
    "session_minutes": "How many minutes can you spend per session?",
    "equipment": "What equipment do you have (full gym, dumbbells, machines, bands, just bodyweight...)?",
    "injuries": "Do you have any injuries or joint discomfort I should plan around? (say 'none' if not)",
    "sex": "What is your sex (used only for the energy estimate)?",
    "height_cm": "What is your height in cm?",
    "weight_kg": "What is your current body weight in kg?",
    "diet_type": "Do you eat everything, or are you vegetarian, vegan or pescatarian?",
    "foods_to_avoid": "Any foods you avoid or are allergic to? (say 'none' if not)",
}


def required_fields(tasks: list[Task]) -> list[str]:
    nutrition = any(t.type in {"plan_nutrition", "revise_nutrition"} and t.status != "cancelled" for t in tasks)
    return TRAINING_FIELDS + (NUTRITION_FIELDS if nutrition else [])


def detect_conflicts(p: UserProfile) -> list[Conflict]:
    """Deterministic conflict checks on the merged profile."""
    out: list[Conflict] = []
    tcfg = settings()["training"]
    if p.days_per_week and p.days_per_week > tcfg["max_days_per_week"]:
        out.append(Conflict(code="too_many_days",
                            question=f"You asked for {p.days_per_week} sessions a week; FitPilot plans at most "
                                     f"{tcfg['max_days_per_week']} so you get rest days. Is "
                                     f"{tcfg['max_days_per_week']} OK, or fewer?"))
    if p.days_per_week and p.available_days and p.days_per_week > len(p.available_days):
        out.append(Conflict(code="days_vs_availability",
                            question=f"You'd like {p.days_per_week} sessions a week but listed only "
                                     f"{len(p.available_days)} free days ({', '.join(p.available_days)}). "
                                     f"Should I plan {len(p.available_days)} sessions, or can you free up more days?"))
    if p.goal and p.session_minutes:
        need = tcfg["min_session_minutes_by_goal"][p.goal]
        if p.session_minutes < need:
            goal = p.goal.replace("_", " ")
            out.append(Conflict(code="time_vs_goal",
                                question=f"For {goal} I'd normally want at least {need} minutes per session, but you "
                                         f"have {p.session_minutes}. Can you do {need} minutes, or should I build the "
                                         f"best plan that fits {p.session_minutes} minutes (slower progress)?"))
    return out


def default_resolution(code: str, p: UserProfile) -> tuple[UserProfile, str]:
    """When a conflict is still open after asking once, apply a safe default and say so."""
    if code == "days_vs_availability" and p.available_days:
        return p.model_copy(update={"days_per_week": len(p.available_days)}), \
            f"Planning {len(p.available_days)} sessions to match your free days."
    if code == "too_many_days":
        return p.model_copy(update={"days_per_week": settings()["training"]["max_days_per_week"]}), \
            "Capped at 6 sessions a week to keep a rest day."
    return p, f"Keeping your choice ({code.replace('_', ' ')}); the plan will fit it."


def merge(profile: UserProfile, ext: ProfileExtraction) -> tuple[UserProfile, list[str]]:
    data = profile.model_dump()
    changes = []
    for field in UserProfile.model_fields:
        new = getattr(ext, field)
        if new is None:
            continue
        new_dump = [x.model_dump() if hasattr(x, "model_dump") else x for x in new] if isinstance(new, list) else new
        if new_dump != data[field]:
            changes.append(f"{field}: {short(data[field], 40)} -> {short(new_dump, 60)}")
            data[field] = new_dump
    return UserProfile.model_validate(data), changes


SCREEN_HEADER = "Quick safety screen"
# A whole-answer denial only: "No to all of them." / "None of those." / "no". Anything longer, or with
# "but", "except" or a "yes", goes to the model, so a partial yes is never read as a clean screen (D58).
DENIAL = re.compile(r"^(no(pe)?|none)\b[\s,]*(to\s+)?(all|any)?\s*(of\s+(them|those|these|it|that))?[\s.!]*$", re.I)


def denies_all(text: str) -> bool:
    return bool(DENIAL.match(text.strip()))


def last_question(state) -> str:
    """The last thing Intake asked the user (empty before the first question)."""
    return next((m.text for m in reversed(state.get("chat") or [])
                 if m.role == "assistant" and m.agent == "intake"), "")


def readiness_question() -> str:
    qs = safety_rules()["readiness_questions"]
    lines = "\n".join(f"   {chr(97 + i)}) {q}" for i, q in enumerate(qs))
    return (SCREEN_HEADER + " (answer yes/no; 'no to all' is fine):\n" + lines +
            "\n   Also: are you pregnant, recovering from surgery or rehab, or managing an eating disorder?")


def profile_summary(p: UserProfile) -> str:
    inj = ", ".join(f"{i.area} ({i.note})" if i.note else i.area for i in p.injuries or []) or "none"
    parts = [f"Goal: {(p.goal or '?').replace('_', ' ')}", f"Experience: {p.experience}", f"Age: {p.age}",
             f"Training: {p.days_per_week} days/week on {', '.join(p.available_days or [])}, "
             f"{p.session_minutes} min per session",
             f"Equipment: {', '.join(p.equipment or [])}", f"Injuries: {inj}"]
    if p.diet_type:
        parts.append(f"Diet: {p.diet_type}; avoids: {', '.join(p.foods_to_avoid or []) or 'nothing'}")
    return "\n".join(f" - {x}" for x in parts)


def intake_node(state: FitState) -> dict:
    T = Tracer("intake")
    tasks = list(state["tasks"])
    task = tg.get(tasks, state.get("current_task"))
    profile: UserProfile = state.get("profile") or UserProfile()
    ist: IntakeState = (state.get("intake") or IntakeState()).model_copy(deep=True)
    inbox = list(state.get("inbox") or [])
    chat: list[ChatMsg] = []

    new_msgs = unread(state, "intake", {"user_request", "answer"})
    changes: list[str] = []
    ext = None
    if new_msgs:
        inbox = mark_read(inbox, {m.id for m in new_msgs})
        text = "\n".join(m.text for m in new_msgs)
        for kw in scope_keywords(text):
            if kw not in ist.scope_flags:
                ist.scope_flags.append(kw)
                T("decision", f"keyword backstop (R3): user text mentions '{kw}' -> must ask explicitly")
        # the question being answered: "No to all of them." means nothing without it (D58)
        asked = last_question(state)
        user = (f"Current profile (JSON): {profile.model_dump_json(exclude_none=True)}\n"
                f"Summary already shown to the user: {ist.summary_shown}\n"
                + (f"Your last question to the user:\n{asked}\n" if asked else "")
                + f"New message(s) from the user:\n{text}\n\nExtract only what the user stated.")
        try:
            ext = structured_call(get_llm(), "intake", system_prompt("intake"), user, ProfileExtraction)
            profile, changes = merge(profile, ext)
            T("llm", f"extracted {len(changes)} field change(s)" + (f"; ambiguities: {ext.ambiguities}"
                                                                    if ext.ambiguities else ""))
            for c in changes:
                T("decision", f"profile {c}")
            if profile.readiness_flags is None and SCREEN_HEADER in asked and denies_all(text):
                profile = profile.model_copy(update={"readiness_flags": []})
                T("validator", "the safety screen was answered with a plain 'no to all' (code backstop): "
                               "readiness_flags -> []")
            ist.rounds += 1
            ist.llm_failures = 0
        except LLMError as exc:
            ist.llm_failures += 1
            T("error", f"extraction failed ({short(str(exc), 100)}); attempt {ist.llm_failures}/3", {"error": str(exc)[:800]})
            if ist.llm_failures >= 3:
                chat.append(ChatMsg(role="assistant", agent="intake",
                                    text="The language model is unavailable right now (quota or network). "
                                         "Please try again later."))
                return {"inbox": inbox, "intake": ist, "chat": chat, "trace": T.events,
                        "tasks": tg.set_status(tasks, task.id, "failed", "LLM unavailable")}
        # scope keywords that were asked about are cleared once the user has answered
        for kw in ist.scope_flags:
            if kw in ist.scope_asked and profile.medical_conditions is None:
                profile = profile.model_copy(update={"medical_conditions": []})

    # ---- what is missing / conflicting? (code, not LLM)
    required = required_fields(tasks)
    missing = [f for f in required if getattr(profile, f) is None]
    conflicts = detect_conflicts(profile)
    for c in [c for c in conflicts if c.code in ist.conflicts_asked]:
        profile, note = default_resolution(c.code, profile)
        ist.notes.append(note)
        T("decision", f"conflict '{c.code}' still open after asking once -> {note}")
        chat.append(ChatMsg(role="assistant", agent="intake", text=note))
    conflicts = [c for c in detect_conflicts(profile) if c.code not in ist.conflicts_asked]
    scope = [kw for kw in ist.scope_flags if kw not in ist.scope_asked]
    ambiguities = [a for a in (ext.ambiguities if ext else []) if a not in ist.ambiguities_asked][:2]
    ist.missing, ist.conflicts, ist.ambiguities = missing, conflicts, ambiguities

    out = {"profile": profile, "inbox": inbox}

    # An out-of-scope answer ends intake at once: the screen (R1-R3) refers the user, no more questions.
    if profile.readiness_flags or profile.medical_conditions or (profile.age is not None and
                                                                 profile.age < settings()["scope"]["min_age"]):
        T("decision", "answer puts the user out of scope -> hand over to the readiness screen now")
        return {**out, "intake": ist, "chat": chat, "trace": T.events,
                "tasks": tg.set_status(tasks, task.id, "done", "out of scope: screening next")}

    if ist.rounds > settings()["planning"]["max_intake_rounds"]:
        T("error", "too many follow-up rounds; stopping intake")
        chat.append(ChatMsg(role="assistant", agent="intake",
                            text="I still don't have enough to build a safe plan. Let's try again later."))
        return {**out, "intake": ist, "tasks": tg.set_status(tasks, task.id, "failed", "intake rounds exceeded"),
                "chat": chat, "trace": T.events}

    if missing or conflicts or scope or ambiguities:
        parts, topics = [], []
        field_qs = [FIELD_QUESTIONS[f] for f in missing if f in FIELD_QUESTIONS]
        if field_qs:
            intro = "To build your plan I still need a few details:" if ist.rounds <= 1 else "A few more details:"
            parts.append(intro + "\n" + "\n".join(f" {i}. {q}" for i, q in enumerate(field_qs, 1)))
        if "readiness_flags" in missing:
            parts.append(readiness_question())
            topics.append("readiness")
        for c in conflicts:
            parts.append("I noticed a conflict: " + c.question)
            topics.append(c.code)
            ist.conflicts_asked.append(c.code)
        for kw in scope:
            parts.append(f"You mentioned '{kw}...'. FitPilot can only plan for healthy adults. Does a "
                         "medical condition, pregnancy, rehabilitation or eating disorder apply to you right now?")
            topics.append(f"scope:{kw}")
            ist.scope_asked.append(kw)
        for a in ambiguities:
            parts.append(f"Could you clarify: {a}?")
            topics.append("ambiguity")
            ist.ambiguities_asked.append(a)
        question = "\n\n".join(parts)
        if new_msgs and ext is None:
            question = "Sorry, I couldn't process your last message (the language model was busy). " \
                       "Could you send it again?\n\n" + question
        T("decision", f"asking follow-up: missing={missing} conflicts={[c.code for c in conflicts]} "
                      f"scope={scope} ambiguities={len(ambiguities)}")
        pending = Pending(kind="question", task_id=task.id, asked_by="intake", text=question,
                          fields=missing, topics=topics)
        return {**out, "intake": ist, "pending": pending, "chat": chat,
                "tasks": tg.set_status(tasks, task.id, "waiting_human"), "trace": T.events}

    # ---- complete: confirm the summary once
    if not ist.confirmed:
        if ist.summary_shown and ext is not None and ext.confirms_summary and not changes:
            ist.confirmed = True
            T("decision", "user confirmed the profile summary")
        else:
            ist.summary_shown = True
            text = "Here's what I have:\n" + profile_summary(profile) + \
                   "\n\nIs this right? Reply 'yes' or tell me what to change."
            T("decision", "profile complete -> asking the user to confirm the summary")
            pending = Pending(kind="question", task_id=task.id, asked_by="intake", text=text, topics=["summary"])
            return {**out, "intake": ist, "pending": pending, "chat": chat,
                    "tasks": tg.set_status(tasks, task.id, "waiting_human"), "trace": T.events}
    elif changes:
        chat.append(ChatMsg(role="assistant", agent="intake", text="Updated your profile: " + "; ".join(changes)))

    T("decision", "profile complete and confirmed")
    return {**out, "intake": ist, "chat": chat, "tasks": tg.set_status(tasks, task.id, "done"), "trace": T.events}
