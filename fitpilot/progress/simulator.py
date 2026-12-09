"""Synthetic training and wellness logs, so weeks of coaching can be shown in seconds.

Given a profile, the program in effect and a seeded random generator, each simulated day writes
the sets the user "did" and a wellness entry (sleep, soreness, energy, body weight). An event
script changes what happens (a lift stalls, sleep drops, a session is missed) and produces the
user events FitPilot must react to (missed_session, travel, pain_report, weekly_checkin).
Everything is deterministic for a given seed (42 by default).

Script format (eval/event_scripts/E*.yaml):
    events:
      - {type: stall, pattern: squat, from_week: 2}          # logs only: that lift stops improving
      - {type: sleep_drop, week: 3, hours: 5.2}               # logs only: poor sleep/recovery that week
      - {type: weight_stall, from_week: 2}                    # logs only: body weight stops changing
      - {type: missed_session, week: 2, day: mon, offer_days: [sat], text: "..."}
      - {type: travel, week: 3, equipment: [dumbbell, bodyweight], text: "..."}   # announced the Sunday before
      - {type: pain_report, week: 2, day: thu, pattern: lunge, area: knee, text: "..."}
      - {type: checkin_note, week: 2, text: "..."}             # what the user writes with that week's check-in
    adherence: 1.0                                           # chance of doing each planned session
"""
from __future__ import annotations

import math
import random
from datetime import date, timedelta
from pathlib import Path

import yaml

from fitpilot.core import clock
from fitpilot.core.config import ROOT
from fitpilot.core.state import NutritionPlan, TrainingBlock, UserProfile
from fitpilot.progress.store import LogStore
from fitpilot.tools import exercises as exlib

SCRIPTS_DIR = ROOT / "eval" / "event_scripts"

# rough starting strength: e1RM as a fraction of body weight, by movement pattern
PATTERN_STRENGTH = {"squat": 1.0, "hinge": 1.2, "lunge": 0.45, "glute": 1.0, "horizontal_push": 0.7,
                    "vertical_push": 0.45, "horizontal_pull": 0.65, "vertical_pull": 0.6, "knee_extension": 0.5,
                    "knee_flexion": 0.4, "lateral_delt": 0.12, "rear_delt": 0.12, "biceps": 0.25,
                    "triceps": 0.25, "calves": 0.6, "core": 0.2, "conditioning": 0.2}
LEVEL_FACTOR = {"beginner": 0.6, "intermediate": 1.0, "advanced": 1.35}
USER_EVENTS = {"missed_session", "travel", "pain_report"}
# movement patterns that load each body area, for pain reports whose scripted pattern is not in the plan
AREA_PATTERNS = {"knee": {"lunge", "squat", "knee_extension", "knee_flexion"}, "hip": {"hinge", "glute", "lunge"},
                 "shoulder": {"vertical_push", "horizontal_push", "lateral_delt"}, "back": {"hinge", "horizontal_pull"},
                 "elbow": {"biceps", "triceps"}, "ankle": {"calves", "lunge"}}


def load_script(name_or_path: str) -> dict:
    path = Path(name_or_path)
    if not path.exists():
        path = SCRIPTS_DIR / f"{name_or_path.upper()}.yaml"
    script = yaml.safe_load(path.read_text(encoding="utf-8"))
    script.setdefault("events", [])
    return script


WEEKLY_PROGRESS = {"beginner": 0.05, "intermediate": 0.035, "advanced": 0.02}


class LogSimulator:
    def __init__(self, user_id: str, profile: UserProfile, store: LogStore, script: dict | None = None,
                 seed: int = 42, weekly_progress: float | None = None):
        self.user_id, self.profile, self.store = user_id, profile, store
        self.script = script or {"events": []}
        self.rng = random.Random(seed)
        # weekly e1RM gain while not stalled: novices gain fastest (a simulation choice, not a finding)
        self.weekly_progress = weekly_progress if weekly_progress is not None else \
            WEEKLY_PROGRESS[profile.experience or "beginner"]
        self.adherence = float(self.script.get("adherence", 1.0))
        self.start_weight = profile.weight_kg or 75.0

    # ---------------------------------------------------------------- script helpers
    def _events(self, type_: str) -> list[dict]:
        return [e for e in self.script["events"] if e["type"] == type_]

    def _stalled(self, exercise_id: str, week: int) -> int | None:
        info = exlib.get(exercise_id) or {}
        for e in self._events("stall"):
            if (e.get("exercise_id") == exercise_id or e.get("pattern") == info.get("pattern")) and week >= e["from_week"]:
                return e["from_week"]
        return None

    def _sleep_drop(self, week: int) -> dict | None:
        return next((e for e in self._events("sleep_drop") if e["week"] == week), None)

    # ---------------------------------------------------------------- simulated physiology
    def true_e1rm(self, exercise_id: str, week: int) -> float:
        info = exlib.get(exercise_id) or {"pattern": "core"}
        base = self.start_weight * PATTERN_STRENGTH.get(info["pattern"], 0.3) * \
            LEVEL_FACTOR[self.profile.experience or "beginner"]
        stall_from = self._stalled(exercise_id, week)
        if not stall_from:
            return base * (1 + self.weekly_progress) ** (week - 1)
        # a stall stops progress from week `from_week` on; `drop` lets it slip a little each week (fatigue)
        drop = next((e.get("drop", 0.0) for e in self._events("stall") if e["from_week"] == stall_from), 0.0)
        return base * (1 + self.weekly_progress) ** max(stall_from - 2, 0) * (1 - drop) ** (week - stall_from + 1)

    def _session_rows(self, session, week: int) -> list[tuple]:
        rows = []
        perf = 0.97 if self._sleep_drop(week) else 1.0
        for ex in session.exercises:
            e1rm = self.true_e1rm(ex.exercise_id, week) * perf * self.rng.gauss(1.0, 0.01)
            target_reps = (ex.rep_low + ex.rep_high) // 2
            weight = max(2.5, round(e1rm / (1 + (target_reps + ex.rir) / 30) / 2.5) * 2.5)
            for set_no in range(1, ex.sets + 1):
                rir = max(0, ex.rir + self.rng.choice([-1, 0, 0, 1]))
                # whole reps only: a lifter completes floor(reps-to-failure), never a rounded-up rep
                reps = max(1, math.floor((e1rm / weight - 1) * 30) - rir - (set_no - 1) // 2)
                rows.append((ex.exercise_id, ex.role, set_no, weight, reps, rir))
        return rows

    def _wellness(self, d: date, week: int, trained_yesterday: bool, weekly_change: float) -> None:
        drop = self._sleep_drop(week)
        if drop:
            sleep = self.rng.gauss(drop.get("hours", 5.3), 0.35)
            quality, soreness, energy = 2, self.rng.choice([3, 4, 4]), self.rng.choice([2, 2, 3])
        else:
            sleep = self.rng.gauss(7.5, 0.35)
            quality = self.rng.choice([3, 4, 4, 5])
            soreness = self.rng.choice([2, 3]) if trained_yesterday else self.rng.choice([1, 2])
            energy = self.rng.choice([3, 4, 4, 5])
        days = (d - self.plan_start).days
        stall = next((e["from_week"] for e in self._events("weight_stall")), None)
        effective_days = min(days, (stall - 1) * 7) if stall else days
        weight = self.start_weight + weekly_change / 7 * effective_days + self.rng.gauss(0, 0.25)
        self.store.log_wellness(self.user_id, d.isoformat(), round(sleep, 1), quality, soreness, energy,
                                round(weight, 1))

    # ---------------------------------------------------------------- one day
    def simulate_day(self, d: date, block: TrainingBlock, plan_start: str,
                     nutrition: NutritionPlan | None = None) -> list[dict]:
        """Write the day's logs and return the user events that happen today (in order)."""
        self.plan_start = date.fromisoformat(plan_start)
        week = clock.week_of(plan_start, d)
        code = clock.weekday_code(d)
        out: list[dict] = []
        trained_yesterday = any(s["date"] == (d - timedelta(days=1)).isoformat() and s["status"] == "done"
                                for s in self.store.sessions(self.user_id))
        if week <= len(block.weeks):
            wk = block.weeks[week - 1]
            for session in [s for s in wk.sessions if s.day == code]:
                missed = next((e for e in self._events("missed_session") if e["week"] == week and e["day"] == code), None)
                if missed or self.rng.random() > self.adherence:
                    self.store.log_session(self.user_id, d.isoformat(), week, session.name, "missed", block.version)
                    if missed:
                        out.append({"type": "missed_session", "week": week, "day": code, "session": session.name,
                                    "offer_days": missed.get("offer_days", []),
                                    "text": missed.get("text", f"I missed {session.name} today.")})
                    continue
                self.store.log_sets(self.user_id, d.isoformat(), week, session.name, self._session_rows(session, week))
                self.store.log_session(self.user_id, d.isoformat(), week, session.name, "done", block.version)
                for pain in self._events("pain_report"):
                    if pain["week"] == week and pain["day"] == code:
                        hit = [e.exercise_id for e in session.exercises
                               if pain.get("exercise_id") == e.exercise_id
                               or (exlib.get(e.exercise_id) or {}).get("pattern") == pain.get("pattern")]
                        if not hit:
                            # the plan has no exercise of the scripted pattern that day (a real-model designer
                            # may avoid lunges for a knee): the pain comes from one that loads the area
                            loads = AREA_PATTERNS.get(pain.get("area") or "", set())
                            hit = [e.exercise_id for e in session.exercises
                                   if (exlib.get(e.exercise_id) or {}).get("pattern") in loads][:1]
                        name = (exlib.get(hit[0]) or {}).get("name", hit[0]).lower() if hit else "session"
                        out.append({"type": "pain_report", "week": week, "day": code, "area": pain.get("area"),
                                    "exercise_ids": hit, "text": pain["text"].replace("{exercise}", name)})
        weekly_change = nutrition.targets.weekly_change_kg if nutrition else 0.0
        self._wellness(d, week, trained_yesterday, weekly_change)
        if code == "sun":
            for t in self._events("travel"):
                if t["week"] == week + 1:
                    out.append({"type": "travel", "week": t["week"], "equipment": t["equipment"],
                                "text": t.get("text", "I'm travelling next week.")})
            checkin = {"type": "weekly_checkin", "week": week}
            note = next((n["text"] for n in self._events("checkin_note") if n["week"] == week), None)
            if note:
                checkin["text"] = note
            out.append(checkin)
        for ev in out:
            self.store.log_event(self.user_id, d.isoformat(), ev["type"], str(ev))
        return out
