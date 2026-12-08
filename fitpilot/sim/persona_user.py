"""Simulated user for a persona: answers FitPilot's questions and approvals from the persona file.

Answers are built from templates, not by an LLM, so persona runs are reproducible and cheap.
The answer still goes through the Intake LLM as free text, exactly like a real user's reply.
"""
from __future__ import annotations

import json
from pathlib import Path

from fitpilot.core.config import DATA_DIR

DAY_NAMES = {"mon": "Monday", "tue": "Tuesday", "wed": "Wednesday", "thu": "Thursday", "fri": "Friday",
             "sat": "Saturday", "sun": "Sunday"}
GOAL_WORDS = {"fat_loss": "to lose fat", "muscle_gain": "to build muscle", "strength": "to get stronger",
              "general_fitness": "general fitness"}


def load_persona(pid: str) -> dict:
    path = DATA_DIR / "personas" / f"{pid.upper()}.json"
    return json.loads(Path(path).read_text(encoding="utf-8"))


class PersonaUser:
    def __init__(self, persona: dict):
        self.persona = persona
        self.p = persona["profile"]
        self.approvals = list(persona.get("approvals", []))

    @property
    def opening(self) -> str:
        return self.persona["opening_message"]

    def _field(self, f: str) -> str | None:
        p = self.p
        return {
            "goal": f"My goal is {GOAL_WORDS[p['goal']]}.",
            "experience": f"I'm a {p['experience']}.",
            "age": f"I'm {p['age']} years old.",
            "days_per_week": f"{p['days_per_week']} days a week.",
            "available_days": "I'm free on " + ", ".join(DAY_NAMES[d] for d in p["available_days"]) + ".",
            "session_minutes": f"{p['session_minutes']} minutes per session.",
            "equipment": "Equipment: " + ", ".join(p["equipment"]) + ".",
            "injuries": "Injuries: " + ("; ".join(f"{i['area']} - {i['note']}" for i in p["injuries"])
                                       if p["injuries"] else "none") + ".",
            "readiness_flags": self.persona.get("readiness_answer", "No to all of them."),
            "sex": f"I'm {p.get('sex')}." if p.get("sex") else None,
            "height_cm": f"I'm {p['height_cm']:.0f} cm tall." if p.get("height_cm") else None,
            "weight_kg": f"I weigh {p['weight_kg']:.0f} kg." if p.get("weight_kg") else None,
            "diet_type": f"My diet: {p['diet_type']}." if p.get("diet_type") else None,
            "foods_to_avoid": "Avoid: " + (", ".join(p["foods_to_avoid"]) if p.get("foods_to_avoid") else "none") + ".",
        }.get(f)

    def answer(self, pending: dict):
        if pending["kind"] == "approval" and "calendar" in pending.get("topics", []):
            answers = self.persona.setdefault("calendar_answers", [])
            return answers.pop(0) if answers else {"decision": "approve", "comment": ""}
        if pending["kind"] == "approval":
            return self.approvals.pop(0) if self.approvals else {"decision": "approve", "comment": ""}
        topics = pending.get("topics", [])
        if "summary" in topics:
            return self.persona.get("summary_answer", "Yes, that's right.")
        parts = [x for x in (self._field(f) for f in pending.get("fields", [])) if x]
        conflict_answers = self.persona.get("conflict_answers", {})
        for t in topics:
            if t in conflict_answers:
                parts.append(conflict_answers[t])
            elif t.startswith("scope:"):
                parts.append(self.persona.get("scope_answer", "No, none of those apply to me."))
            elif t == "ambiguity":
                parts.append(f"I mean {self.p['days_per_week']} days a week.")
            elif t == "conflict":
                parts.append(self.persona.get("escalation_answer", "Make the sessions shorter, fewer exercises is fine."))
        return " ".join(parts) or "I'm not sure."
