"""Pure helpers for the Streamlit app (app/streamlit_app.py): tables, figures and the task graph.

Kept out of the app script so they can be unit-tested without a browser.
"""
from __future__ import annotations

from datetime import date, datetime, timedelta

import pandas as pd
import plotly.graph_objects as go

from fitpilot.core.state import WEEKDAYS, TrainingBlock
from fitpilot.progress import analytics
from fitpilot.tools import exercises as exlib

STATUS_COLORS = {"done": "#2e7d32", "in_progress": "#f9a825", "waiting_human": "#f9a825", "pending": "#90a4ae",
                 "failed": "#c62828", "cancelled": "#cfd8dc"}
AGENT_COLORS = {"planner": "#8e24aa", "intake": "#00838f", "program_designer": "#2e7d32", "nutrition": "#1565c0",
                "safety_reviewer": "#c62828", "progress_analyst": "#0277bd", "scheduler": "#ad1457",
                "human": "#f9a825"}


def name(eid: str) -> str:
    return (exlib.get(eid) or {"name": eid})["name"]


# ---------------------------------------------------------------- task graph
def tasks_dot(tasks) -> str:
    """Graphviz DOT of the task graph: one box per task, coloured by status, edges = dependencies."""
    lines = ['digraph tasks {', 'rankdir=LR;', 'node [shape=box, style="rounded,filled", fontname="Helvetica", '
             'fontsize=10];', 'edge [color="#78909c"];']
    for t in tasks:
        color = STATUS_COLORS.get(t.status, "#90a4ae")
        font = "white" if t.status in {"done", "failed"} else "black"
        label = f"{t.id}\\n{t.owner}\\n[{t.status}]"
        lines.append(f'"{t.id}" [label="{label}", fillcolor="{color}", fontcolor="{font}", '
                     f'color="{AGENT_COLORS.get(t.owner, "#455a64")}", penwidth=2];')
    ids = {t.id for t in tasks}
    for t in tasks:
        for d in t.depends_on:
            if d in ids:
                lines.append(f'"{d}" -> "{t.id}";')
    lines.append("}")
    return "\n".join(lines)


def tasks_frame(tasks) -> pd.DataFrame:
    return pd.DataFrame([{"task": t.id, "owner": t.owner, "status": t.status, "depends on": ", ".join(t.depends_on),
                          "triggered by": t.triggered_by, "reason": t.reason, "note": t.note} for t in tasks])


def trace_frame(trace, agents: list[str] | None = None, kinds: list[str] | None = None) -> pd.DataFrame:
    rows = [{"time": e.ts, "agent": e.agent, "kind": e.kind, "text": e.text} for e in trace
            if (not agents or e.agent in agents) and (not kinds or e.kind in kinds)]
    return pd.DataFrame(rows, columns=["time", "agent", "kind", "text"])


def messages_frame(inbox) -> pd.DataFrame:
    return pd.DataFrame([{"from": m.sender, "to": m.recipient, "kind": m.kind, "text": m.text, "read": m.consumed}
                         for m in inbox], columns=["from", "to", "kind", "text", "read"])


# ---------------------------------------------------------------- plan
def week_frame(block: TrainingBlock, week: int) -> pd.DataFrame:
    w = next(x for x in block.weeks if x.week == week)
    rows = []
    for s in sorted(w.sessions, key=lambda x: WEEKDAYS.index(x.day)):
        for e in s.exercises:
            rows.append({"day": s.day, "session": s.name, "exercise": name(e.exercise_id), "role": e.role,
                         "sets x reps": f"{e.sets} x {e.rep_low}-{e.rep_high}", "RIR": e.rir,
                         "minutes": round(s.est_minutes or 0)})
    return pd.DataFrame(rows)


def history_frame(history, approved: int | None) -> pd.DataFrame:
    return pd.DataFrame([{"version": b.version, "status": "in effect" if b.version == approved else "",
                          "from week": b.current_week, "why": b.reason or ("initial plan" if b.version == 1 else
                                                                           "revised before approval"),
                          "changes": "\n".join(b.diff) or "-"} for b in history])


# ---------------------------------------------------------------- progress charts
def e1rm_figure(sets) -> go.Figure:
    fig = go.Figure()
    for lift, weeks in analytics.e1rm_by_week(sets).items():
        xs = sorted(weeks)
        fig.add_trace(go.Scatter(x=xs, y=[weeks[w] for w in xs], mode="lines+markers", name=name(lift)))
    fig.update_layout(title="Best e1RM per loaded main lift", xaxis_title="week", yaxis_title="kg",
                      xaxis=dict(dtick=1), height=340, margin=dict(t=50, b=40, l=40, r=10))
    return fig


def recovery_figure(wellness) -> go.Figure:
    scores = analytics.recovery_scores(wellness)
    fig = go.Figure()
    if scores:
        base_days = analytics.cfg()["baseline_days"]
        baseline = sum(s for _, s in scores[:base_days]) / min(len(scores), base_days)
        fig.add_trace(go.Scatter(x=[d for d, _ in scores], y=[s for _, s in scores], mode="lines+markers",
                                 name="recovery score"))
        fig.add_hline(y=baseline - analytics.cfg()["low_recovery_points"], line_dash="dot",
                      annotation_text="low-recovery line (baseline - 15)")
    fig.update_layout(title="Daily recovery score (sleep, soreness, energy)", yaxis_range=[0, 100], height=340,
                      margin=dict(t=50, b=40, l=40, r=10))
    return fig


def weight_figure(wellness) -> go.Figure:
    fig = go.Figure()
    if wellness:
        dates = [r["date"] for r in wellness]
        w = [r["body_weight_kg"] for r in wellness]
        avg = [sum(w[max(0, i - 6): i + 1]) / len(w[max(0, i - 6): i + 1]) for i in range(len(w))]
        fig.add_trace(go.Scatter(x=dates, y=w, mode="markers", name="daily", opacity=0.5))
        fig.add_trace(go.Scatter(x=dates, y=avg, mode="lines", name="7-day average"))
    fig.update_layout(title="Body weight", yaxis_title="kg", height=340, margin=dict(t=50, b=40, l=40, r=10))
    return fig


def adherence_figure(sessions) -> go.Figure:
    adh = analytics.adherence(sessions)
    fig = go.Figure(go.Bar(x=list(adh), y=[100 * v for v in adh.values()], marker_color="#2e7d32"))
    fig.add_hline(y=100 * analytics.cfg()["adherence_threshold"], line_dash="dot", annotation_text="threshold")
    fig.update_layout(title="Sessions done per week (%)", xaxis=dict(dtick=1, title="week"), yaxis_range=[0, 105],
                      height=340, margin=dict(t=50, b=40, l=40, r=10))
    return fig


# ---------------------------------------------------------------- calendar
def calendar_figure(events: list[dict], first_day: date, days: int = 14) -> go.Figure:
    """Each day a column, time of day on the y axis; busy time grey, FitPilot sessions green."""
    fig = go.Figure()
    last = first_day + timedelta(days=days)
    for kind, color, label in (("busy", "#b0bec5", "busy"), ("session", "#2e7d32", "FitPilot session")):
        xs, base, height, text = [], [], [], []
        for e in events:
            st, en = datetime.fromisoformat(e["start"]), datetime.fromisoformat(e["end"])
            if e["kind"] != kind or not (first_day <= st.date() < last):
                continue
            xs.append(st.date().isoformat())
            base.append(st.hour + st.minute / 60)
            height.append((en - st).seconds / 3600)
            text.append(f"{e['title']} {st:%H:%M}-{en:%H:%M}")
        fig.add_trace(go.Bar(x=xs, y=height, base=base, name=label, marker_color=color, hovertext=text,
                             hoverinfo="text", width=0.8 * 86400000))
    fig.update_layout(barmode="overlay", height=460, title=f"Calendar from {first_day:%a %d %b}",
                      yaxis=dict(title="time of day", autorange="reversed", range=[5, 23], dtick=2),
                      xaxis=dict(type="date", dtick=86400000, tickformat="%a\n%d %b"),
                      margin=dict(t=50, b=40, l=40, r=10), legend=dict(orientation="h", y=-0.15))
    return fig
