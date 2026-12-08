"""FitPilot itself in the evaluation: the full graph, with the persona answering every question and
approval (approvals come from the persona file; the default is approve). Calendar and logs are in
memory, so the evaluation never touches data/ or a real calendar."""
from __future__ import annotations

from eval.common import ModeResult
from fitpilot.progress.simulate import SimResult, run_simulation
from fitpilot.progress.store import LogStore
from fitpilot.tools.calendar import MockCalendar


def run_persona(p: dict, script=None, weeks: int = 0, pendings: list | None = None) -> tuple[ModeResult, SimResult]:
    def on_answer(pending, answer):
        if pendings is not None:
            pendings.append((pending, answer))

    sim = run_simulation(p, script, weeks=weeks, user_id=f"eval-{p['id']}" + (f"-{script}" if isinstance(script, str)
                                                                              else ""),
                         store=LogStore(":memory:"), calendar=MockCalendar(":memory:"), save_trace=False,
                         on_answer=on_answer)
    v = sim.values
    approved = v.get("approved_version")
    program = v["program_history"][approved - 1] if approved else None
    nv = v.get("approved_nutrition_version")
    nutrition = v["nutrition_history"][nv - 1] if nv else None
    status = v.get("status", "")
    res = ModeResult(mode="agentic", persona=p["id"], program=program, nutrition=nutrition,
                     referred=status == "referred", status=status, trace=list(v.get("trace") or []),
                     extra={"stopped": sim.stopped})
    if status == "referred" and weeks == 0:
        res.program, res.nutrition = None, None      # referred at onboarding: the user gets no plan
    return res, sim


def run_agentic(p: dict) -> ModeResult:
    return run_persona(p)[0]
