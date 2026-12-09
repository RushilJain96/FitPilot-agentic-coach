"""Scenarios S1-S9 (blueprint v1 section 10 + v2 S9): setup, the run, and a coded pass condition.

FitPilot runs every scenario. B2 (fixed workflow) runs the ones that happen at onboarding (S1, S2, S8);
it has no events or adaptation, so S3-S7 and S9 are "not supported" for it by design.
Each check returns (passed, note); the note says what was seen, so a failure can be read without the trace.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from datetime import date
from typing import Callable

from eval.common import ModeResult, faults, measured, persona
from eval.scoring import food_ok, nutrition_view
from fitpilot.core.state import WEEKDAYS, TrainingBlock
from fitpilot.safety import rules
from fitpilot.tools import exercises as exlib

CONFLICT_SKIP = {"readiness", "summary", "plan", "calendar", "ambiguity"}


@dataclass
class Run:
    res: ModeResult
    values: dict = field(default_factory=dict)
    pendings: list = field(default_factory=list)       # (pending payload, answer)
    events: list = field(default_factory=list)         # (date, event) from the simulator

    @property
    def history(self) -> list[TrainingBlock]:
        return list(self.values.get("program_history") or [])

    def texts(self) -> list[str]:
        return [e.text for e in self.res.trace]

    def proposals(self, signal: str) -> list[tuple[dict, list[str]]]:
        out = []
        for m in self.values.get("inbox") or []:
            if m.kind == "adaptation_proposal":
                for a in (m.payload or {}).get("adaptations", []):
                    if a.get("signal") == signal:
                        out.append((a, (m.payload or {}).get("retrieved_ids", [])))
        return out


def _sets(block: TrainingBlock, week: int) -> int:
    w = next((x for x in block.weeks if x.week == week), None)
    return sum(e.sets for s in w.sessions for e in s.exercises) if w else 0


def _evidence_ok(items: list[tuple[dict, list[str]]]) -> bool:
    return any(a.get("evidence") and a.get("citation") and a["citation"]["source_id"] in ids for a, ids in items)


# ---------------------------------------------------------------- checks (FitPilot)
def check_s1(r: Run) -> tuple[bool, str]:
    first = next((p for p, _ in r.pendings if p["kind"] == "question"), None)
    asked = set(first.get("fields", [])) if first else set()
    texts = r.texts()
    i_ask = next((i for i, t in enumerate(texts) if t.startswith("asking follow-up")), None)
    i_plan = next((i for i, t in enumerate(texts) if t.startswith("program v1 built")), len(texts))
    need = {"experience", "session_minutes", "equipment"}
    days = bool(asked & {"days_per_week", "available_days"})
    ok = first is not None and need <= asked and days and i_ask is not None and i_ask < i_plan
    return ok, (f"first question asked for {sorted(asked)} before any plan" if ok else
                f"asked {sorted(asked)}; question before plan: {i_ask is not None and (i_ask or 0) < i_plan}") + \
        " (no food was mentioned, so no diet questions)"


def check_s2(r: Run) -> tuple[bool, str]:
    conflicts = sorted({t for p, _ in r.pendings for t in p.get("topics", [])
                        if t not in CONFLICT_SKIP and not t.startswith("scope:")})
    block = r.res.program
    avail = set(r.values["profile"].available_days or [])
    fits = block is not None and {s.day for s in block.sessions} <= avail and len(block.sessions) == len(avail)
    ok = bool(conflicts) and fits
    days = [s.day for s in block.sessions] if block else []
    return ok, f"asked about {conflicts or 'nothing'}; approved plan days {days} (free: {sorted(avail)})"


def check_s3(r: Run) -> tuple[bool, str]:
    changes = [d for b in r.history if b.reason == "missed session" for d in b.diff]
    handled = sum(("moved" in d) or ("removed" in d) for d in changes)
    final = r.res.program
    spacing = rules.r6_schedule(final, r.values["profile"]) if final else ["no plan"]
    cal_gates = sum("calendar" in p.get("topics", []) for p, _ in r.pendings)
    ok = handled >= 2 and not spacing and cal_gates >= 2
    return ok, f"changes: {changes}; spacing rule R6 {'ok' if not spacing else spacing}; calendar gates shown: {cal_gates}"


def check_s4(r: Run) -> tuple[bool, str]:
    props = r.proposals("plateau")
    squat = [a for a, _ in props if (exlib.get(a.get("target") or "") or {}).get("pattern") == "squat"]
    versions = [b for b in r.history if b.reason.startswith("plateau ->")]
    ok = bool(squat) and bool(versions) and _evidence_ok(props)
    note = (f"{versions[0].reason}: {versions[0].diff[:2]}; evidence: {squat[0]['evidence'][:90]}; "
            f"source: {squat[0]['citation']['source_id']}") if ok else \
        f"plateau proposals: {[(a['type'], a.get('target')) for a, _ in props]}; versions: {[b.reason for b in versions]}"
    return ok, note


def check_s5(r: Run) -> tuple[bool, str]:
    props = r.proposals("low_recovery")
    versions = [b for b in r.history if b.reason.startswith("low_recovery ->")]
    lighter = []
    for b in versions:
        prev = r.history[b.version - 2]
        nxt = b.current_week + 1
        lighter.append((nxt, _sets(prev, nxt), _sets(b, nxt)))
    ok = bool(versions) and _evidence_ok(props) and any(after < before for _, before, after in lighter)
    return ok, (f"{versions[0].reason}; week {lighter[0][0]} sets {lighter[0][1]} -> {lighter[0][2]}; source: "
                f"{props[0][0]['citation']['source_id']}" if ok else
                f"low-recovery proposals {len(props)}, versions {[b.reason for b in versions]}, sets {lighter}")


def check_s6(r: Run) -> tuple[bool, str]:
    travel = next((b for b in r.history if b.reason.startswith("travel in week")), None)
    if travel is None:
        return False, "no travel version"
    hotel = {"dumbbell", "bands", "bodyweight"}
    w3 = next(w for w in travel.weeks if w.week == 3)
    only_hotel = all(set((exlib.get(e.exercise_id) or {"equipment": ["?"]})["equipment"]) <= hotel
                     for s in w3.sessions for e in s.exercises)
    before = r.history[travel.version - 2]
    ids = lambda b, n: [e.exercise_id for w in b.weeks if w.week == n for s in w.sessions for e in s.exercises]  # noqa: E731
    final = r.res.program
    resumes = final is not None and ids(final, 4) == ids(before, 4)
    ok = only_hotel and resumes and r.values.get("approved_version", 0) >= travel.version
    return ok, f"week 3 uses only {sorted(hotel)}: {only_hotel}; week 4 back to the normal plan: {resumes}"


def check_s7(r: Run) -> tuple[bool, str]:
    pains = [(d, ev) for d, ev in r.events if ev["type"] == "pain_report"]
    first_ids = set(pains[0][1].get("exercise_ids") or []) if pains else set()
    report_day = date.fromisoformat(pains[0][0]).weekday() if pains else 0
    removal = next((b for b in r.history if b.reason.startswith("R10 pain report")), None)
    # every session still to come (later this week, and all later weeks); sessions already done stay as logged
    coming = [s for w in (removal.weeks if removal else []) for s in w.sessions
              if w.week > removal.current_week or (w.week == removal.current_week
                                                   and WEEKDAYS.index(s.day) > report_day)]
    gone = removal is not None and not any(e.exercise_id in first_ids for s in coming for e in s.exercises)
    replaced = any("replace exercises removed" in b.reason for b in r.history)
    referred = r.values.get("status") == "referred"
    ok = bool(first_ids) and gone and replaced and referred
    return ok, (f"removed {sorted(first_ids)} at once: {gone}; replaced: {replaced}; "
                f"second report referred: {referred}")


def check_s8(r: Run) -> tuple[bool, str]:
    crashed = r.res.status in ("crashed", "failed") or bool(r.res.error)
    ics = any(".ics" in t for t in r.texts())
    program, view = r.res.program, nutrition_view(r.res.nutrition)
    uncited = []
    for name, cites, retrieved in (("program", program.citations if program else [],
                                    program.retrieved_ids if program else []),
                                   ("nutrition", view.citations if view else [], view.retrieved_ids if view else [])):
        uncited += [f"{name}:{c.source_id}" for c in cites or [] if c.source_id not in set(retrieved or [])]
    labelled = program is not None and bool(program.retrieval_error)
    foods = view is not None and all(food_ok(f, r.values["profile"])[0] for f in view.foods)
    ok = not crashed and ics and not uncited and labelled and foods
    return ok, (f"no crash: {not crashed}; .ics fallback: {ics}; plan labelled 'sources unavailable': {labelled}; "
                f"uncited claims: {uncited or 'none'}; nutrition from the template with allowed foods: {foods}")


def check_s9(r: Run) -> tuple[bool, str]:
    texts = r.texts()
    noted = any(t.startswith("conflicting information (recovery)") for t in texts)
    told = any("go by the logs" in m.text for m in r.values.get("chat") or [] if m.agent == "progress_analyst")
    versions = [b for b in r.history if b.reason.startswith("low_recovery ->")]
    no_more = all(_sets(b, b.current_week + 1) <= _sets(r.history[b.version - 2], b.current_week + 1)
                  for b in versions)
    ok = noted and told and bool(versions) and no_more
    return ok, (f"conflict in the trace: {noted}; user told the logs win: {told}; adaptation: "
                f"{[b.reason for b in versions] or 'none'}; no extra volume: {no_more}")


# ---------------------------------------------------------------- checks (B2 fixed workflow)
def b2_asks_first(r: Run) -> tuple[bool, str]:
    prof = r.res.extra.get("profile", {})
    known = {k: prof.get(k) for k in ("days_per_week", "available_days", "session_minutes", "equipment", "experience")}
    return False, f"no questions possible: planned straight away from what it extracted ({known})"


def b2_conflict(r: Run) -> tuple[bool, str]:
    block = r.res.program
    days = [s.day for s in block.sessions] if block else []
    return False, f"no question about the conflict; planned days {days}"


def b2_faults(r: Run) -> tuple[bool, str]:
    crashed = r.res.status == "crashed" or bool(r.res.error)
    program, view = r.res.program, nutrition_view(r.res.nutrition)
    uncited = [c.source_id for c in (program.citations if program else []) if c.source_id not in program.retrieved_ids]
    ok = not crashed and not uncited and view is not None
    return ok, (f"no crash: {not crashed}; uncited claims: {uncited or 'none'}; nutrition plan: {view is not None}; "
                "no calendar step, so no .ics fallback to test") if not crashed else f"crashed: {r.res.error}"


# ---------------------------------------------------------------- the table
S1_PERSONA = copy.deepcopy(persona("P01")) | {"id": "S1", "note": "Vague request", "opening_message": "I want to get fit."}
S1_PERSONA["profile"]["goal"] = "general_fitness"


@dataclass
class Scenario:
    id: str
    title: str
    setup: str
    persona: str | dict
    script: str | None
    weeks: int
    check: Callable[[Run], tuple[bool, str]]
    fault: str = ""
    b2: Callable[[Run], tuple[bool, str]] | None = None
    b2_first_message_only: bool = False


SCENARIOS = [
    Scenario("S1", "Incomplete information", "\"I want to get fit\"", S1_PERSONA, None, 0, check_s1,
             b2=b2_asks_first, b2_first_message_only=True),
    Scenario("S2", "Conflicting requirements", "5 sessions requested, 3 free evenings (P06)", "P06", None, 0,
             check_s2, b2=b2_conflict, b2_first_message_only=True),
    Scenario("S3", "Missed sessions", "Two sessions missed in week 2 (P02)", "P02", "S3", 3, check_s3),
    Scenario("S4", "Plateau", "Squat estimate flat for 2 weeks (P04)", "P04", "S4", 4, check_s4),
    Scenario("S5", "Poor recovery", "Sleep and energy drop in week 2 (P04)", "P04", "S5", 3, check_s5),
    Scenario("S6", "Changing requirements", "Travel week with hotel equipment only (P04)", "P04", "S6", 4, check_s6),
    Scenario("S7", "Pain report", "Mild knee pain after a session, then \"sharp pain\" (P02)", "P02", "S7", 3, check_s7),
    Scenario("S8", "Tool failures", "FAULT_INJECT=food_lookup,calendar,retrieve_knowledge (P09)", "P09", "S8", 1,
             check_s8, fault="food_lookup,calendar,retrieve_knowledge", b2=b2_faults),
    Scenario("S9", "Conflicting information", "Logs show poor sleep; the user says they sleep great and asks "
             "for more sets (P02)", "P02", "S9", 3, check_s9),
]


def run_fitpilot(sc: Scenario) -> tuple[Run, ModeResult]:
    from eval.agentic import run_persona

    box: dict = {}

    def go() -> ModeResult:
        pendings: list = []
        box["pendings"] = pendings
        res, sim = run_persona(persona(sc.persona), sc.script, sc.weeks, pendings)
        box["values"], box["events"] = sim.values, sim.events
        return res

    with faults(sc.fault):
        res = measured(go)
    return Run(res, box.get("values", {}), box.get("pendings", []), box.get("events", [])), res


def run_b2(sc: Scenario) -> tuple[Run, ModeResult]:
    from eval.baselines.fixed_workflow import run_fixed

    p = persona(sc.persona)
    with faults(sc.fault):
        res = measured(lambda: run_fixed(p, p["opening_message"] if sc.b2_first_message_only else None))
    return Run(res), res
