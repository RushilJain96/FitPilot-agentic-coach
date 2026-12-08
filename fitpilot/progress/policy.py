"""Adaptation policy: which changes each signal allows (code, not LLM judgement; DECISIONS D37).

The Progress Analyst LLM chooses among these and explains its choice; `validate` drops anything
the detected signals do not allow, so the model cannot, for example, cut calories because a lift
stalled or add volume when recovery is poor.
"""
from __future__ import annotations

from fitpilot.core.config import settings
from fitpilot.core.state import Adaptation, Signal

ALLOWED: dict[str, list[str]] = {
    "on_track": ["continue"],
    "plateau": ["change_rep_scheme", "swap_variation"],
    "low_recovery": ["reduce_volume", "deload_forward"],
    "low_adherence": ["shorten_sessions", "drop_session"],
    "weight_off_target": ["calorie_adjust"],
}
OWNER = {"change_rep_scheme": "program_designer", "swap_variation": "program_designer",
         "reduce_volume": "program_designer", "deload_forward": "program_designer",
         "shorten_sessions": "program_designer", "drop_session": "program_designer",
         "calorie_adjust": "nutrition", "continue": None}
# what each adaptation is cited for (R11 checks the citation was retrieved)
DECISION = {"change_rep_scheme": "rep_range", "swap_variation": "progression", "reduce_volume": "recovery",
            "deload_forward": "deload", "shorten_sessions": "adaptation", "drop_session": "adaptation",
            "calorie_adjust": "energy_target", "continue": "progression"}


def policy_for_prompt() -> str:
    return "\n".join(f"- {sig}: {', '.join(types)}" for sig, types in ALLOWED.items())


def validate(adaptations: list[Adaptation], signals: list[Signal]) -> tuple[list[Adaptation], list[str]]:
    present = {s.type for s in signals}
    plateaued = {s.target for s in signals if s.type == "plateau"}
    accepted, notes, seen = [], [], set()
    for a in adaptations:
        if a.type == "continue":
            continue
        if a.signal not in present:
            notes.append(f"rejected {a.type}: signal '{a.signal}' was not detected")
        elif a.type not in ALLOWED[a.signal]:
            notes.append(f"rejected {a.type}: not allowed for {a.signal} (allowed: {ALLOWED[a.signal]})")
        elif a.signal == "plateau" and a.target not in plateaued:
            notes.append(f"rejected {a.type}: '{a.target}' is not a plateaued lift ({sorted(plateaued)})")
        elif a.type == "calorie_adjust" and (a.kcal_change is None or a.kcal_change == 0
                                             or abs(a.kcal_change) > settings()["progress"]["max_kcal_change"]):
            notes.append(f"rejected calorie_adjust: change {a.kcal_change} kcal outside 1-"
                         f"{settings()['progress']['max_kcal_change']} kcal")
        elif (a.type, a.target) in seen:
            notes.append(f"dropped duplicate {a.type}")
        else:
            seen.add((a.type, a.target))
            accepted.append(a)
    return accepted, notes


def default_adaptations(signals: list[Signal], weight_target: float | None = None,
                        actual_change: float | None = None) -> list[Adaptation]:
    """Code fallback when the Analyst LLM is unavailable: the first allowed option per signal."""
    out = []
    for s in signals:
        if s.type == "on_track":
            continue
        kind = ALLOWED[s.type][0]
        kcal = None
        if kind == "calorie_adjust":
            too_slow = weight_target is not None and actual_change is not None and actual_change > weight_target
            kcal = -100 if too_slow else 100
        out.append(Adaptation(type=kind, signal=s.type, target=s.target, kcal_change=kcal, evidence=s.detail))
    return out
