"""Progress analytics: plain, tested code that turns logs into signals (DECISIONS D37).

* adherence      = completed / planned sessions per week
* e1RM per loaded main lift per week from the best set (Epley, reps + RIR as reps-to-failure)
* plateau        = a main lift whose latest weekly best e1RM is not >= 1% above its previous best
* recovery score = 0-100 per day from sleep, sleep quality, soreness and energy; a day is low when it is
                   15 points under the user's own baseline (first 14 days) or under 50
* weight trend   = change of the 7-day average body weight per week, compared with the plan's target
"""
from __future__ import annotations

from statistics import mean

from fitpilot.core.config import settings
from fitpilot.core.state import Signal
from fitpilot.progress.store import LogStore
from fitpilot.tools import exercises as exlib


def cfg() -> dict:
    return settings()["progress"]


def e1rm(weight: float, reps: int, rir: int) -> float:
    return round(weight * (1 + (reps + rir) / 30), 1)


def adherence(sessions: list[dict]) -> dict[int, float]:
    """Share of each week's planned sessions that were done; a missed session made up later counts as done."""
    by_week: dict[int, dict[str, bool]] = {}
    for s in sessions:
        week = by_week.setdefault(s["week"], {})
        week[s["session"]] = week.get(s["session"], False) or s["status"] == "done"
    return {w: round(sum(v.values()) / len(v), 2) for w, v in sorted(by_week.items())}


# e1RM only means something when the load can be changed in small steps; bodyweight and band
# exercises progress by reps or variation and are not judged for plateaus (a stated limitation)
LOADED = {"barbell", "dumbbell", "kettlebell", "machine", "cable"}


def tracked(exercise_id: str) -> bool:
    return bool(set((exlib.get(exercise_id) or {}).get("equipment", [])) & LOADED)


def e1rm_by_week(sets: list[dict]) -> dict[str, dict[int, float]]:
    out: dict[str, dict[int, float]] = {}
    for r in sets:
        if r["role"] != "main" or not tracked(r["exercise_id"]):
            continue
        val = e1rm(r["weight_kg"], r["reps"], r["rir"])
        lift = out.setdefault(r["exercise_id"], {})
        lift[r["week"]] = max(lift.get(r["week"], 0), val)
    return out


def plateaus(trend: dict[str, dict[int, float]], week: int, skip_weeks: set[int] = frozenset()) -> list[Signal]:
    """A main lift plateaus when this week's best e1RM is not at least `margin` above its previous best.

    Weeks in `skip_weeks` (deload, reduced-volume and travel weeks) are not comparable and are ignored.
    """
    out = []
    margin = cfg()["plateau_margin"]
    if week in skip_weeks:
        return out
    for lift, all_weeks in trend.items():
        weeks = {w: v for w, v in all_weeks.items() if w not in skip_weeks}
        if week not in weeks or len(weeks) < cfg()["plateau_weeks"]:
            continue
        previous = [v for w, v in weeks.items() if w < week]
        if previous and weeks[week] < max(previous) * (1 + margin):
            name = (exlib.get(lift) or {"name": lift})["name"]
            out.append(Signal(type="plateau", target=lift, week=week,
                              detail=f"{name}: best e1RM {weeks[week]} kg in week {week} vs {max(previous)} kg "
                                     f"before ({'no improvement' if margin == 0 else f'needs +{margin:.0%}'})"))
    return out


def recovery_scores(wellness: list[dict]) -> list[tuple[str, float]]:
    out = []
    for r in wellness:
        parts = [min(r["sleep_hours"] / 8, 1.0), r["sleep_quality"] / 5, (6 - r["soreness"]) / 5, r["energy"] / 5]
        out.append((r["date"], round(100 * mean(parts), 1)))
    return out


def low_recovery(wellness: list[dict], week_dates: list[str], week: int) -> tuple[list[Signal], dict]:
    scores = recovery_scores(wellness)
    if not scores:
        return [], {}
    baseline = mean(s for _, s in scores[:cfg()["baseline_days"]])
    week_scores = [(d, s) for d, s in scores if d in week_dates]
    low = [(d, s) for d, s in week_scores if s < baseline - cfg()["low_recovery_points"] or s < 50]
    info = {"baseline": round(baseline, 1), "week_mean": round(mean(s for _, s in week_scores), 1) if week_scores else None,
            "low_days": len(low)}
    if len(low) >= cfg()["low_recovery_days"]:
        avg_sleep = mean(r["sleep_hours"] for r in wellness if r["date"] in week_dates)
        return [Signal(type="low_recovery", week=week,
                       detail=f"{len(low)} low-recovery days in week {week} (week mean {info['week_mean']} vs "
                              f"baseline {info['baseline']}; average sleep {avg_sleep:.1f} h)")], info
    return [], info


def weight_trend(wellness: list[dict]) -> list[float]:
    """Weekly change of the 7-day average body weight (kg/week), oldest first."""
    weights = [r["body_weight_kg"] for r in wellness]
    avgs = [mean(weights[i:i + 7]) for i in range(0, len(weights) - 6, 7)]
    return [round(b - a, 2) for a, b in zip(avgs, avgs[1:])]


def weight_signal(wellness: list[dict], target: float | None, week: int) -> list[Signal]:
    if target is None:
        return []
    changes = weight_trend(wellness)
    tol = cfg()["weight_tolerance_kg_week"]
    if len(changes) >= 2 and all(abs(c - target) > tol for c in changes[-2:]):
        return [Signal(type="weight_off_target", week=week,
                       detail=f"weight changed {changes[-2]:+} and {changes[-1]:+} kg/week, target {target:+} kg/week")]
    return []


def analyse(store: LogStore, user_id: str, week: int, week_dates: list[str], weight_target: float | None,
            skip_weeks: set[int] = frozenset()) -> dict:
    """Everything the Progress Analyst needs for the check-in at the end of `week`, as compact numbers."""
    sessions = store.sessions(user_id, until=week_dates[-1])
    sets = store.sets(user_id, until=week_dates[-1])
    wellness = store.wellness(user_id, until=week_dates[-1])
    adh = adherence(sessions)
    trend = e1rm_by_week(sets)
    signals: list[Signal] = plateaus(trend, week, set(skip_weeks))
    rec_signals, rec_info = low_recovery(wellness, week_dates, week)
    notes = []
    if rec_signals and signals:      # a dip during poor recovery is fatigue, not a plateau: fix recovery first
        notes.append("plateau signals set aside this week: lifts dipped during low recovery ("
                     + ", ".join(s.target for s in signals) + ")")
        signals = []
    signals += rec_signals
    if adh.get(week, 1.0) < cfg()["adherence_threshold"]:
        signals.append(Signal(type="low_adherence", week=week,
                              detail=f"completed {adh[week]:.0%} of planned sessions in week {week} "
                                     f"(threshold {cfg()['adherence_threshold']:.0%})"))
    signals += weight_signal(wellness, weight_target, week)
    if not signals:
        signals.append(Signal(type="on_track", week=week, detail="progressing, recovering and training as planned"))
    return {"week": week, "adherence": adh, "e1rm_by_week": trend, "recovery": rec_info,
            "weight_change_per_week": weight_trend(wellness), "weight_target_per_week": weight_target,
            "skipped_weeks": sorted(skip_weeks), "notes": notes, "signals": [s.model_dump() for s in signals]}


# ---------------------------------------------------------------- conflicting information (S9)
# What the user says can disagree with what their logs show. Code spots the common cases; the
# playbook's priority order (safety > hard constraints > recovery > preferences > goal) decides,
# so the logs win on recovery and adherence, and the user is told why.
RECOVERY_CLAIMS = ("sleeping well", "sleep well", "slept well", "sleeping great", "slept great", "well rested",
                   "fully recovered", "recovering well", "recovered well", "feel great", "feeling great",
                   "not tired", "full of energy", "feel fresh", "feeling fresh")
ADHERENCE_CLAIMS = ("every session", "all my sessions", "all the sessions", "never missed", "didn't miss",
                    "did not miss", "haven't missed")
MORE_WORK = ("more sets", "more volume", "add sets", "add volume", "train harder", "more weight", "push harder",
             "extra session", "more sessions")


def self_report_conflicts(text: str | None, signals: list[Signal]) -> list[dict]:
    """Contradictions between the user's check-in note and the code-computed signals."""
    low = (text or "").lower()
    if not low:
        return []
    by_type = {s.type: s for s in signals}
    out = []
    said = next((c for c in RECOVERY_CLAIMS if c in low), None)
    if said and "low_recovery" in by_type:
        out.append({"topic": "recovery", "said": said, "logs": by_type["low_recovery"].detail,
                    "rule": "recovery comes before preferences (priority 3 over 4): the logs decide"})
    said = next((c for c in ADHERENCE_CLAIMS if c in low), None)
    if said and "low_adherence" in by_type:
        out.append({"topic": "adherence", "said": said, "logs": by_type["low_adherence"].detail,
                    "rule": "the logged sessions decide; the plan is adjusted to what was actually done"})
    asked = next((c for c in MORE_WORK if c in low), None)
    if asked and ("low_recovery" in by_type or "low_adherence" in by_type):
        worst = by_type.get("low_recovery") or by_type["low_adherence"]
        out.append({"topic": "request", "said": asked, "logs": worst.detail,
                    "rule": "more work is not allowed while recovery or adherence is low (priority 3 over 4)"})
    return out
