"""Run a persona through onboarding and then N simulated weeks of training with scripted events.

    onboarding (persona answers)  ->  plan approved, block starts on a Monday
    for each simulated day:  write logs  ->  send the day's events to the graph  ->  persona answers

The same code drives the CLI (`fitpilot simulate`), the tests and the evaluation scenarios.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Callable

from fitpilot.core import clock
from fitpilot.core.config import reset_faults
from fitpilot.core.config import settings
from fitpilot.progress.simulator import LogSimulator, load_script
from fitpilot.progress.store import LogStore, get_store, set_store
from fitpilot.runner import Runner
from fitpilot.sim.persona_user import PersonaUser, load_persona
from fitpilot.tools import calendar as cal


@dataclass
class SimResult:
    runner: Runner
    user_id: str
    days: int = 0
    events: list[tuple[str, dict]] = field(default_factory=list)   # (date, event)
    stopped: str | None = None                                       # why the simulation ended early

    @property
    def values(self) -> dict:
        return self.runner.values


def run_simulation(persona_id: str | dict, script: str | dict | None = None, weeks: int = 4, user_id: str | None = None,
                   checkpointer=None, on_trace=None, on_event: Callable[[date, dict], None] | None = None,
                   store: LogStore | None = None, seed: int = 42, save_trace: bool = True,
                   on_answer: Callable[[dict, object], None] | None = None,
                   calendar: cal.MockCalendar | None = None) -> SimResult:
    data = load_persona(persona_id) if isinstance(persona_id, str) else persona_id   # a dict = inline persona
    persona_id = data["id"]
    persona = PersonaUser(data)

    def answer(pending: dict):
        a = persona.answer(pending)
        if on_answer:
            on_answer(pending, a)
        return a

    script = load_script(script) if isinstance(script, str) else (script or {"id": "none", "events": []})
    user_id = user_id or f"{persona_id}-{script.get('id', 'sim')}"
    if store is not None:
        set_store(store)          # the agents read the global store
    store = get_store()
    store.clear(user_id)
    clock.set_today(settings()["progress"]["simulation_start"])
    reset_faults()
    if calendar is not None:
        cal.set_calendar(calendar)
    cal.get_calendar().clear(user_id)
    cal.seed_busy(cal.get_calendar(), user_id, data.get("calendar_busy"), clock.today(), 7 * (weeks + 2))
    runner = Runner(user_id, checkpointer, on_trace, save_trace=save_trace)
    runner.reset()
    result = SimResult(runner, user_id)
    pending = runner.drive(persona.opening, answer)
    values = runner.values
    if pending is not None or values.get("status") != "approved":
        result.stopped = f"onboarding ended with status '{values.get('status')}'"
        return result

    sim = LogSimulator(user_id, values["profile"], store, script, seed)
    start = date.fromisoformat(values["plan_start"])
    for i in range(weeks * 7):
        day = start + timedelta(days=i)
        clock.set_today(day)
        values = runner.values
        if values.get("status") == "referred":
            result.stopped = f"user referred on {day - timedelta(days=1)}"
            break
        block = values["program_history"][values["approved_version"] - 1]
        nv = values.get("approved_nutrition_version")
        nutrition = values["nutrition_history"][nv - 1] if nv else None
        for ev in sim.simulate_day(day, block, values["plan_start"], nutrition):
            result.events.append((day.isoformat(), ev))
            if on_event:
                on_event(day, ev)
            runner.drive_event(ev, answer)
        result.days = i + 1
    return result
