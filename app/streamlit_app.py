"""FitPilot web UI (Streamlit, one page with tabs).

    uv run streamlit run app/streamlit_app.py

The UI drives the same Runner as the CLI and the tests: every message, approval and progress
event goes through the LangGraph agents, and the trace streams live while they work.
"""
from __future__ import annotations

import json
import os
import sys
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:                       # `streamlit run` does not install the package path
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from fitpilot import exports, ui  # noqa: E402
from fitpilot.core import clock  # noqa: E402
from fitpilot.core.config import reset_faults  # noqa: E402
from fitpilot.core.llm import LLMError, get_llm  # noqa: E402
from fitpilot.core.state import WEEKDAYS  # noqa: E402
from fitpilot.graph import sqlite_checkpointer  # noqa: E402
from fitpilot.progress.simulator import LogSimulator, load_script  # noqa: E402
from fitpilot.progress.store import get_store  # noqa: E402
from fitpilot.runner import Runner  # noqa: E402
from fitpilot.sim.persona_user import PersonaUser, load_persona  # noqa: E402
from fitpilot.tools import calendar as cal  # noqa: E402

st.set_page_config(page_title="FitPilot", page_icon=":material/fitness_center:", layout="wide")

PERSONAS = ["(none)"] + [p.stem for p in sorted((ROOT / "data" / "personas").glob("P*.json"))]
SCRIPTS = ["(none)"] + [p.stem for p in sorted((ROOT / "eval" / "event_scripts").glob("E*.yaml"))]
FAULTS = ["calendar", "calendar:1", "calendar_write", "retrieve_knowledge", "exercise_search", "energy_calculator",
          "food_lookup", "progress_analytics", "llm_planner", "llm_program_designer", "llm_nutrition",
          "llm_progress_analyst"]
EQUIPMENT = ["dumbbell", "bands", "bodyweight", "kettlebell", "barbell", "machine", "cable", "bench", "pullup_bar"]
AREAS = ["knee", "shoulder", "lower_back", "wrist", "elbow", "hip", "ankle", "neck"]
ss = st.session_state


# ---------------------------------------------------------------- shared resources
@st.cache_resource
def checkpointer():
    return sqlite_checkpointer()


def runner() -> Runner:
    key = f"runner:{ss.user_id}"
    if key not in ss:
        ss[key] = Runner(ss.user_id, checkpointer())
    return ss[key]


def persona() -> PersonaUser | None:
    pid = ss.get("persona_id", "(none)")
    if pid == "(none)":
        return None
    key = f"persona:{ss.user_id}:{pid}"
    if key not in ss:
        ss[key] = PersonaUser(load_persona(pid))
    return ss[key]


def apply_clock() -> None:
    clock.set_today(ss.get("sim_today"))


def seed_calendar(user_id: str) -> None:
    c = cal.get_calendar()
    if not c.events(user_id, kind="busy"):
        p = persona()
        cal.seed_busy(c, user_id, p.persona.get("calendar_busy") if p else None, clock.today() - timedelta(days=1), 84)


# ---------------------------------------------------------------- running the agents with a live trace
def run(label: str, fn, *args) -> None:
    """Run one turn of the graph and stream the trace into a status box while the agents work."""
    r = runner()
    lines: list[str] = []
    with st.status(label, expanded=True) as box:
        view = st.empty()

        def on_event(ev):
            lines.append(f"{ev.ts}  {ev.agent:<16} {ev.kind:<10} {ev.text}")
            view.code("\n".join(lines[-30:]), language=None)

        r.on_event = on_event
        try:
            fn(*args)
            box.update(label=f"{label}: done ({len(lines)} trace events)", state="complete", expanded=False)
        except LLMError as exc:
            box.update(label=f"{label}: the LLM failed", state="error")
            st.error(f"LLM error: {exc}")
        finally:
            r.on_event = lambda ev: None
    ss.last_run = (label, lines)


def answer_pending(answer) -> None:
    run("Agents working", runner().resume, answer)
    process_queue()
    st.rerun()


def process_queue() -> None:
    """Send queued progress events one by one; stop when the agents need the user."""
    r = runner()
    while ss.get("queue") and r.pending() is None:
        day_iso, ev = ss.queue.pop(0)
        clock.set_today(day_iso)
        run(f"{day_iso}: {ev['type'].replace('_', ' ')}", r.send_event, ev)
    apply_clock()


# ---------------------------------------------------------------- sidebar
def sidebar() -> None:
    sb = st.sidebar
    sb.title("FitPilot")
    sb.caption("Multi-agent fitness, nutrition and recovery coach. Not medical advice.")
    ss.setdefault("user_id", "demo")
    user = sb.text_input("User", ss.user_id, help="Each user has their own saved conversation and plan.")
    if user != ss.user_id:
        ss.user_id = user
        st.rerun()
    sb.selectbox("Simulated user (persona)", PERSONAS, key="persona_id",
                 help="A persona from data/personas answers FitPilot's questions for demos.")
    c1, c2 = sb.columns(2)
    if c1.button("Start over", width="stretch", help="Forget this user's conversation, logs and calendar"):
        r = runner()
        r.reset()
        get_store().clear(ss.user_id)
        cal.get_calendar().clear(ss.user_id)
        for k in [k for k in ss if k.startswith(("persona:", "sim:")) or k in {"queue", "sim_today", "last_run"}]:
            del ss[k]
        apply_clock()
        seed_calendar(ss.user_id)
        st.rerun()
    p = persona()
    if p is not None and c2.button("Persona starts", width="stretch", disabled=runner().exists()):
        seed_calendar(ss.user_id)
        run("Agents working", runner().send, p.opening)
        st.rerun()

    sb.divider()
    sb.subheader("Failure injection")
    chosen = sb.multiselect("Make these fail on purpose", FAULTS, key="faults",
                            help="FAULT_INJECT: watch retries and fallbacks in the trace.")
    if ",".join(chosen) != os.environ.get("FAULT_INJECT", ""):
        os.environ["FAULT_INJECT"] = ",".join(chosen)
        reset_faults()
    flaw = sb.toggle("Demo: make draft v1 too long", help="Shows the Safety Reviewer sending a plan back")
    os.environ["FITPILOT_DEMO_FLAW"] = "overlong_session" if flaw else ""

    sb.divider()
    try:
        llm = get_llm()
        usage = llm.usage
        sb.caption(f"LLM: **{llm.name}**  \ncalls this session: {usage.calls}, tokens in/out: "
                   f"{usage.input_tokens}/{usage.output_tokens}, cache hits: {usage.cache_hits}")
    except LLMError as exc:
        sb.error(str(exc))
    sb.caption(f"Today (FitPilot clock): **{clock.today():%a %d %b %Y}**")


# ---------------------------------------------------------------- chat tab
def render_pending(pending: dict) -> None:
    p = persona()
    if pending["kind"] == "question":
        with st.chat_message("assistant", avatar=":material/help:"):
            st.markdown(f"**{pending['asked_by'].replace('_', ' ').title()} asks:**\n\n{pending['text']}")
        if p is not None and st.button("Let the persona answer", key="persona_q"):
            answer_pending(p.answer(pending))
        st.caption("Type your answer in the box below.")
        return
    calendar_gate = "calendar" in pending.get("topics", [])
    with st.container(border=True):
        st.markdown("#### " + ("Calendar changes need your OK" if calendar_gate else "Approval needed"))
        st.text(pending["text"])
        a, b, c = st.columns(3)
        if a.button("Approve", type="primary", width="stretch", key="approve"):
            answer_pending({"decision": "approve", "comment": ""})
        if calendar_gate:
            when = b.text_input("Other times", placeholder="e.g. mornings at 7:00", label_visibility="collapsed")
            if b.button("Use these times", width="stretch", disabled=not when):
                answer_pending({"decision": "edit", "comment": when})
            if c.button("Keep my calendar out of it", width="stretch"):
                answer_pending({"decision": "reject", "comment": ""})
        else:
            change = b.text_input("What should change?", placeholder="e.g. add arm work, shorter sessions",
                                  label_visibility="collapsed")
            if b.button("Request changes", width="stretch", disabled=not change):
                answer_pending({"decision": "edit", "comment": change})
            if c.button("Reject", width="stretch"):
                answer_pending({"decision": "reject", "comment": ""})
        if p is not None and st.button("Let the persona decide", key="persona_a"):
            answer_pending(p.answer(pending))


def chat_tab(values: dict, pending: dict | None) -> None:
    if not values:
        st.info("Tell FitPilot your goal below (for example: *I want to get stronger, 3 days a week, I have "
                "dumbbells at home*), or pick a persona in the sidebar and press **Persona starts**.")
    for m in values.get("chat", []):
        if m.role == "user":
            st.chat_message("user").markdown(m.text)
        else:
            with st.chat_message("assistant", avatar=":material/smart_toy:"):
                st.caption(m.agent.replace("_", " ") if m.agent else "FitPilot")
                st.markdown(m.text)
    if pending is not None:
        render_pending(pending)
    if values.get("status") == "approved" and pending is None and not ss.get("queue"):
        st.success("Your plan is approved. See the **Plan** tab; log progress in the **Progress** tab.")
    if ss.get("last_run"):
        label, lines = ss.last_run
        with st.expander(f"Trace of the last run: {label} ({len(lines)} events)"):
            st.code("\n".join(lines), language=None)


def on_chat(text: str) -> None:
    pending = runner().pending()
    if pending is None:
        seed_calendar(ss.user_id)
        run("Agents working", runner().send, text)
    elif pending["kind"] == "question":
        run("Agents working", runner().resume, text)
    else:      # typing while an approval is open means "change this"
        run("Agents working", runner().resume, {"decision": "edit", "comment": text})
    process_queue()
    st.rerun()


# ---------------------------------------------------------------- plan tab
def plan_tab(values: dict) -> None:
    history = values.get("program_history") or []
    if not history:
        st.info("No plan yet.")
        return
    approved = values.get("approved_version")
    versions = [b.version for b in history]
    default = versions.index(approved) if approved in versions else len(versions) - 1
    v = st.selectbox("Program version", versions, index=default,
                     format_func=lambda x: f"v{x}" + (" (in effect)" if x == approved else ""))
    block = history[v - 1]
    left, right = st.columns([3, 2])
    left.markdown(f"**{block.split_id}**, from week {block.current_week}"
                  + (f" | {block.reason}" if block.reason else "") + (" | fallback design" if block.degraded else ""))
    left.caption(block.rationale)
    if values.get("plan_start"):
        right.metric("Block starts", date.fromisoformat(values["plan_start"]).strftime("%a %d %b %Y"))
    tabs = st.tabs([f"Week {w.week}: {w.focus.split(':')[0]}" for w in block.weeks])
    for t, w in zip(tabs, block.weeks):
        with t:
            st.caption(w.focus + (f" | travel equipment: {', '.join(w.equipment_override)}" if w.equipment_override else ""))
            st.dataframe(ui.week_frame(block, w.week), hide_index=True, width="stretch")
    if block.diff:
        with st.expander(f"What changed in v{block.version}", expanded=True):
            st.markdown("\n".join(f"- {d}" for d in block.diff))
    with st.expander("All versions"):
        st.dataframe(ui.history_frame(history, approved), hide_index=True, width="stretch")

    nv = values.get("approved_nutrition_version")
    nutrition = values["nutrition_history"][nv - 1] if nv else values.get("nutrition")
    if nutrition is not None:
        st.subheader(f"Nutrition v{nutrition.version}")
        t = nutrition.targets
        c = st.columns(4)
        c[0].metric("Energy", f"{t.kcal} kcal", f"{t.adjustment_pct:+.0f}% of {t.tdee}")
        c[1].metric("Protein", f"{t.protein_g} g", f"{t.protein_g_per_kg} g/kg")
        c[2].metric("Fat / carbs", f"{t.fat_g} / {t.carbs_g} g")
        c[3].metric("Planned change", f"{t.weekly_change_kg:+} kg/week")
        rows = [{"meal": m.name if i == 0 else "", "food": x.name, "grams": round(x.grams), "kcal": round(x.kcal),
                 "protein g": round(x.protein_g)} for m in nutrition.meals for i, x in enumerate(m.items)]
        st.dataframe(rows, hide_index=True, width="stretch")
        if nutrition.grocery_list:
            with st.expander("Grocery list (per week)"):
                st.dataframe([{"food": g.get("name"), "grams per week": round(g.get("grams_per_week", 0))}
                              for g in nutrition.grocery_list], hide_index=True)
        st.caption("Food values are approximate (hand-entered per 100 g).")

    cites = [(k, c) for k, art in (("program", block), ("nutrition", nutrition)) if art is not None
             for c in art.citations]
    if cites:
        from fitpilot.rag.store import get_retriever
        docs = get_retriever().docs
        st.subheader("Why: sources behind the decisions")
        st.dataframe([{"plan": k, "decision": c.decision, "claim": c.claim, "source": c.source_id,
                       "link": getattr(docs.get(c.source_id), "url", "")} for k, c in cites],
                     hide_index=True, width="stretch",
                     column_config={"link": st.column_config.LinkColumn("link")})
    for art in (block, nutrition):
        if art is not None and art.retrieval_error:
            st.warning(f"Sources unavailable for this version ({art.retrieval_error}); it follows FitPilot's "
                       "coded playbook and safety rules only.")

    st.subheader("Export")
    d1, d2, d3 = st.columns(3)
    d1.download_button("Plan (Markdown)", exports.plan_markdown(values), f"fitpilot-{ss.user_id}.md",
                       width="stretch")
    sessions = exports.sessions_for_export(values, ss.user_id)
    d2.download_button("Sessions (.ics)", cal.to_ics([{**e, "description": exports.session_description(
        block, e["week"], e["session"])} for e in sessions]), f"fitpilot-{ss.user_id}.ics", "text/calendar",
        width="stretch", disabled=not sessions)
    d3.download_button("Plan (JSON)", json.dumps({"program": block.model_dump(mode="json"),
                                                  "nutrition": nutrition.model_dump(mode="json") if nutrition else None},
                                                 indent=1), f"fitpilot-{ss.user_id}.json", width="stretch")


# ---------------------------------------------------------------- progress tab
def simulate_days(n: int, script: str) -> None:
    r = runner()
    values = r.values
    key = f"sim:{ss.user_id}:{script}"
    if key not in ss:
        ss[key] = LogSimulator(ss.user_id, values["profile"], get_store(),
                               load_script(script) if script != "(none)" else None)
    sim = ss[key]
    day = ss.get("sim_today") or date.fromisoformat(values["plan_start"])
    day = date.fromisoformat(day) if isinstance(day, str) else day
    ss.setdefault("queue", [])
    for _ in range(n):
        values = r.values
        if r.pending() is not None or ss.queue or values.get("status") == "referred":
            break
        clock.set_today(day)
        block = values["program_history"][values["approved_version"] - 1]
        nv = values.get("approved_nutrition_version")
        nutrition = values["nutrition_history"][nv - 1] if nv else None
        ss.queue += [(day.isoformat(), ev) for ev in sim.simulate_day(day, block, values["plan_start"], nutrition)]
        day += timedelta(days=1)
        ss.sim_today = day.isoformat()
        process_queue()


def event_form(values: dict) -> None:
    today = clock.today()
    week = clock.week_of(values["plan_start"], today)
    block = values["program_history"][values["approved_version"] - 1]
    kind = st.selectbox("Tell FitPilot", ["Missed today's session", "Pain during an exercise", "Travel next week",
                                          "Weekly check-in"])
    code = clock.weekday_code(today)
    wk = next((w for w in block.weeks if w.week == week), None)
    if kind == "Missed today's session":
        todays = [s.name for s in (wk.sessions if wk else []) if s.day == code]
        session = st.selectbox("Session", todays or ["(no session today)"])
        offer = st.multiselect("Free days I could use instead", WEEKDAYS)
        ev = {"type": "missed_session", "week": week, "day": code, "session": session, "offer_days": offer,
              "text": f"I missed {session} today." + (f" I'm free on {', '.join(offer)}." if offer else "")}
        ok = bool(todays)
    elif kind == "Pain during an exercise":
        ex_ids = sorted({e.exercise_id for w in block.weeks if w.week >= week for s in w.sessions for e in s.exercises})
        hit = st.multiselect("Which exercise?", ex_ids, format_func=ui.name)
        area = st.selectbox("Where?", AREAS)
        text = st.text_input("Describe it", "It ached a bit during the exercise.")
        ev = {"type": "pain_report", "week": week, "day": code, "area": area, "exercise_ids": hit, "text": text}
        ok = bool(hit and text)
    elif kind == "Travel next week":
        eq = st.multiselect("Equipment there", EQUIPMENT, default=["dumbbell", "bands"])
        ev = {"type": "travel", "week": week + 1, "equipment": eq,
              "text": f"I'm travelling next week; I'll only have {', '.join(eq) or 'my bodyweight'}."}
        ok = True
    else:
        ev = {"type": "weekly_checkin", "week": week}
        ok = True
    if st.button("Send to FitPilot", type="primary", disabled=not ok or runner().pending() is not None):
        ss.setdefault("queue", []).append((today.isoformat(), ev))
        process_queue()
        st.rerun()


def progress_tab(values: dict) -> None:
    if not values.get("plan_start") or not values.get("approved_version"):
        st.info("Approve a plan first; then simulate or report how training goes.")
        return
    left, right = st.columns([1, 2])
    with left:
        with st.container(border=True):
            st.markdown("**Simulate training** (writes plausible logs; scripted events)")
            script = st.selectbox("Event script", SCRIPTS, help="E1: stall, missed session, knee pain, travel, poor "
                                                                "sleep; E2: red-flag pain; E3: weight stall, missed sessions")
            c1, c2 = st.columns(2)
            busy = runner().pending() is not None or bool(ss.get("queue"))
            if c1.button("+1 day", width="stretch", disabled=busy):
                simulate_days(1, script)
                st.rerun()
            if c2.button("+1 week", width="stretch", disabled=busy):
                simulate_days(7, script)
                st.rerun()
            if busy:
                st.warning("FitPilot is waiting for you in the **Chat** tab.")
            st.caption(f"Simulated today: {clock.today():%a %d %b} (week "
                       f"{clock.week_of(values['plan_start'], clock.today())})")
        with st.container(border=True):
            st.markdown("**Or tell FitPilot yourself**")
            event_form(values)
    with right:
        store = get_store()
        sets, wellness, sessions = store.sets(ss.user_id), store.wellness(ss.user_id), store.sessions(ss.user_id)
        if not sessions and not wellness:
            st.info("No logs yet. Simulate a few days.")
            return
        a, b = st.columns(2)
        a.plotly_chart(ui.e1rm_figure(sets), width="stretch")
        b.plotly_chart(ui.adherence_figure(sessions), width="stretch")
        a.plotly_chart(ui.recovery_figure(wellness), width="stretch")
        b.plotly_chart(ui.weight_figure(wellness), width="stretch")
    reviews = [m for m in values.get("chat", []) if m.agent == "progress_analyst"]
    if reviews:
        st.subheader("Weekly check-ins")
        for m in reviews[::-1]:
            st.markdown(f"- {m.text}")


# ---------------------------------------------------------------- calendar tab
def calendar_tab(values: dict) -> None:
    calendar = cal.get_calendar()
    events = calendar.events(ss.user_id)
    start =date.fromisoformat(values["plan_start"]) if values.get("plan_start") else clock.today()
    first = st.date_input("From", max(start, clock.today() - timedelta(days=clock.today().weekday())))
    st.plotly_chart(ui.calendar_figure(events, first, 14), width="stretch")
    sync = values.get("calendar_sync")
    st.caption(f"Mock calendar ({Path(calendar.path).name}), never a real one. "
               + ("Calendar sync is **off** (you said no)." if sync is False else
                  f"Matches plan v{values.get('calendar_version')}." if values.get("calendar_version") else
                  "No sessions written yet."))
    sessions = [e for e in events if e["kind"] == "session"]
    if sessions:
        st.dataframe([{"when": f"{e['start'][:10]} {e['start'][11:16]}-{e['end'][11:16]}", "session": e["title"],
                       "plan version": e["program_version"]} for e in sessions], hide_index=True)


# ---------------------------------------------------------------- agents tab
def agents_tab(values: dict) -> None:
    tasks = values.get("tasks") or []
    if not tasks:
        st.info("The task graph appears once you send a message.")
        return
    st.subheader("Task graph")
    st.caption("Proposed by the Planner LLM, validated by code (invariants), dispatched by priority. "
               "Green = done, yellow = running/waiting, grey = pending or cancelled.")
    st.graphviz_chart(ui.tasks_dot(tasks), width="stretch")
    with st.expander("Tasks as a table"):
        st.dataframe(ui.tasks_frame(tasks), hide_index=True, width="stretch")
    st.subheader("Messages between agents")
    st.dataframe(ui.messages_frame(values.get("inbox") or []), hide_index=True, width="stretch")
    st.subheader("Trace")
    trace = values.get("trace") or []
    c1, c2 = st.columns(2)
    agents = c1.multiselect("Agents", sorted({e.agent for e in trace}))
    kinds = c2.multiselect("Kinds", sorted({e.kind for e in trace}),
                           help="plan, route, tool, llm, message, decision, human, validator, error, info")
    df = ui.trace_frame(trace, agents, kinds)
    st.dataframe(df.iloc[::-1], hide_index=True, width="stretch", height=420)
    st.caption(f"{len(df)} of {len(trace)} events. Full trace file: data/traces/{ss.user_id}.jsonl")


# ---------------------------------------------------------------- page
def main() -> None:
    apply_clock()
    sidebar()
    r = runner()
    values = r.values
    pending = r.pending()
    status = values.get("status", "new")
    st.title("FitPilot")
    st.caption(f"User **{ss.user_id}** | status: **{status}**"
               + (" | waiting for you" if pending else "")
               + (f" | plan v{values.get('approved_version')} in effect" if values.get("approved_version") else ""))
    if status == "referred":
        st.error("FitPilot has referred you to a professional and paused the plan (see the chat).")
    chat, plan, progress, calendar, agents = st.tabs(["Chat", "Plan", "Progress", "Calendar", "Agents & trace"])
    with chat:
        chat_tab(values, pending)
    with plan:
        plan_tab(values)
    with progress:
        progress_tab(values)
    with calendar:
        calendar_tab(values)
    with agents:
        agents_tab(values)
    placeholder = "Answer FitPilot..." if pending and pending["kind"] == "question" else \
        "Tell FitPilot what to change..." if pending else "Message FitPilot..."
    if text := st.chat_input(placeholder):
        on_chat(text)


main()
