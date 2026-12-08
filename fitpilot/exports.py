"""Exports: the approved plan as Markdown and JSON, and the sessions as an .ics file (DECISIONS D44).

Files go to ``exports/<user>/`` (git-ignored: they contain personal data). Writing local files
is not an external action, so it needs no approval; the calendar write does.
"""
from __future__ import annotations

import json
from datetime import date, datetime, timedelta
from pathlib import Path

from fitpilot.core.config import ROOT
from fitpilot.core.state import WEEKDAYS, TrainingBlock
from fitpilot.tools import calendar as cal
from fitpilot.tools import exercises as exlib

EXPORT_DIR = ROOT / "exports"
DISCLAIMER = ("FitPilot is a general-wellness tool for healthy adults, not medical advice. Stop and see a "
              "professional if anything hurts sharply, swells or gets worse.")


def user_dir(user_id: str) -> Path:
    safe = "".join(ch for ch in user_id if ch.isalnum() or ch in "-_") or "user"
    d = EXPORT_DIR / safe
    d.mkdir(parents=True, exist_ok=True)
    return d


def _name(eid: str) -> str:
    return (exlib.get(eid) or {"name": eid})["name"]


def session_description(block: TrainingBlock, week: int, session: str) -> str:
    w = next((x for x in block.weeks if x.week == week), None)
    s = next((x for x in w.sessions if x.name == session), None) if w else None
    if s is None:
        return ""
    lines = [f"Week {week}: {w.focus}"] + [f"- {_name(e.exercise_id)}: {e.sets} x {e.rep_low}-{e.rep_high}, "
                                            f"RIR {e.rir}" for e in s.exercises]
    return "\n".join(lines + ["", f"Plan v{block.version}. {DISCLAIMER}"])


def write_ics(user_id: str, schedule: list[dict], block: TrainingBlock | None, name: str = "sessions.ics") -> Path:
    events = [{**e, "description": session_description(block, e["week"], e["session"]) if block else ""}
              for e in schedule]
    path = user_dir(user_id) / name
    path.write_text(cal.to_ics(events, f"FitPilot ({user_id})"), encoding="utf-8", newline="")
    return path


def sessions_for_export(values: dict, user_id: str) -> list[dict]:
    """Calendar events if the calendar has them; otherwise the plan's sessions at the preferred time."""
    try:
        events = cal.get_calendar().events(user_id, kind="session")
    except Exception:
        events = []
    if events:
        return [{"title": e["title"], "start": e["start"], "end": e["end"], "week": e["week"],
                 "session": e["session"], "id": e["id"]} for e in events]
    block = _approved(values)
    if block is None or not values.get("plan_start"):
        return []
    start = date.fromisoformat(values["plan_start"])
    pref = (values.get("calendar_prefs") or {}).get("preferred_time") or cal.cfg()["preferred_time"]
    h, m = (int(x) for x in pref.split(":"))
    out = []
    for w in block.weeks:
        for s in w.sessions:
            d = start + timedelta(days=7 * (w.week - 1) + WEEKDAYS.index(s.day))
            st = datetime(d.year, d.month, d.day, h, m)
            en = st + timedelta(minutes=cal.session_minutes(s.est_minutes))
            out.append({"title": cal.title_for(s.name, w.week), "start": st.isoformat(timespec="minutes"),
                        "end": en.isoformat(timespec="minutes"), "week": w.week, "session": s.name})
    return out


def _approved(values: dict) -> TrainingBlock | None:
    v = values.get("approved_version")
    return values["program_history"][v - 1] if v else values.get("program")


def plan_markdown(values: dict) -> str:
    from fitpilot.rag.store import get_retriever

    p = values.get("profile")
    block = _approved(values)
    nv = values.get("approved_nutrition_version")
    nutrition = values["nutrition_history"][nv - 1] if nv else values.get("nutrition")
    out = ["# Your FitPilot plan", "", f"> {DISCLAIMER}", ""]
    if p is not None:
        out += ["## Profile", "", f"Goal: {p.goal}; experience: {p.experience}; {p.days_per_week} days a week "
                f"({', '.join(p.available_days or [])}); {p.session_minutes} min per session; equipment: "
                f"{', '.join(p.equipment or [])}; injuries: "
                f"{', '.join(i.area for i in p.injuries) if p.injuries else 'none'}.", ""]
    if block is not None:
        start = values.get("plan_start")
        out += [f"## Training plan v{block.version} ({block.split_id})" + (f", starting {start}" if start else ""),
                "", block.rationale, ""]
        for w in block.weeks:
            out += [f"### Week {w.week}: {w.focus}", ""]
            if w.equipment_override:
                out += [f"Travel week: equipment {', '.join(w.equipment_override)}.", ""]
            out += ["| Day | Session | Exercise | Sets x reps | RIR |", "|---|---|---|---|---|"]
            for s in sorted(w.sessions, key=lambda x: WEEKDAYS.index(x.day)):
                for i, e in enumerate(s.exercises):
                    out.append(f"| {s.day if i == 0 else ''} | {s.name if i == 0 else ''} | {_name(e.exercise_id)} "
                               f"| {e.sets} x {e.rep_low}-{e.rep_high} | {e.rir} |")
            out.append("")
    history = values.get("program_history") or []
    if len(history) > 1:
        out += ["## Plan changes", ""]
        for b in history[1:]:
            if b.diff:
                out += [f"- **v{b.version}** ({b.reason or 'revision'}): " + "; ".join(b.diff)]
        out.append("")
    if nutrition is not None:
        t = nutrition.targets
        out += [f"## Nutrition v{nutrition.version}", "",
                f"{t.kcal} kcal/day ({t.adjustment_pct:+.0f}% of about {t.tdee} kcal maintenance), protein "
                f"{t.protein_g} g, fat {t.fat_g} g, carbs {t.carbs_g} g. Planned change "
                f"{t.weekly_change_kg:+} kg/week.", "", "### Example day", "",
                "| Meal | Food | Grams | kcal | Protein g |", "|---|---|---|---|---|"]
        for m in nutrition.meals:
            for i, x in enumerate(m.items):
                out.append(f"| {m.name if i == 0 else ''} | {x.name} | {x.grams:.0f} | {x.kcal:.0f} | {x.protein_g:.0f} |")
        if nutrition.grocery_list:
            out += ["", "### Grocery list (per week)", ""]
            out += [f"- {g.get('name', g.get('food_id'))}: {g.get('grams_per_week', 0):.0f} g"
                    for g in nutrition.grocery_list]
        out += ["", "Food values are approximate (hand-entered per 100 g).", ""]
    cites = [c for art in (block, nutrition) if art is not None for c in art.citations]
    if cites:
        try:
            docs = get_retriever().docs
        except Exception:
            docs = {}
        out += ["## Sources", ""]
        seen = set()
        for c in cites:
            if (c.decision, c.source_id) in seen:
                continue
            seen.add((c.decision, c.source_id))
            doc = docs.get(c.source_id)
            ref = f"[{doc.title}]({doc.url})" if doc is not None else c.source_id
            out.append(f"- **{c.decision}**: {c.claim} ({ref})")
        out.append("")
    return "\n".join(out)


def export_all(user_id: str, values: dict) -> dict[str, Path]:
    d = user_dir(user_id)
    paths = {}
    (d / "plan.md").write_text(plan_markdown(values), encoding="utf-8")
    paths["markdown"] = d / "plan.md"
    data = {k: (v.model_dump(mode="json") if hasattr(v, "model_dump") else v) for k, v in values.items()
            if k in {"profile", "plan_start", "approved_version", "approved_nutrition_version"}}
    block, nv = _approved(values), values.get("approved_nutrition_version")
    data["program"] = block.model_dump(mode="json") if block is not None else None
    data["nutrition"] = values["nutrition_history"][nv - 1].model_dump(mode="json") if nv else None
    (d / "plan.json").write_text(json.dumps(data, indent=1), encoding="utf-8")
    paths["json"] = d / "plan.json"
    sessions = sessions_for_export(values, user_id)
    if sessions:
        paths["ics"] = write_ics(user_id, sessions, block)
    return paths
