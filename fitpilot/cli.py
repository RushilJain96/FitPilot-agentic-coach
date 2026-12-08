"""FitPilot command line.

    uv run fitpilot smoke                       check the LLM key, structured output and tool calling
    uv run fitpilot chat                        talk to FitPilot yourself (resumes where you left off)
    uv run fitpilot chat --persona P02          a simulated user answers from data/personas/P02.json
    uv run fitpilot show                        print the stored profile, task graph and plan
    uv run fitpilot ingest                      build the embedding index of knowledge_base/ (optional)
    uv run fitpilot rag-eval                    measure retrieval quality (hit@k, MRR)
    uv run fitpilot simulate P02 --events E1    onboard a persona, then simulate 4 weeks of logs and events
    uv run fitpilot export --user P02           write plan.md, plan.json and sessions.ics to exports/<user>/
    uv run fitpilot compact                     shrink data/checkpoints.db (keep each user's latest checkpoint)
"""
from __future__ import annotations

import argparse
import sys

from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table

from fitpilot.core.trace import TraceEvent

console = Console()
AGENT_STYLE = {"planner": "magenta", "intake": "cyan", "program_designer": "green", "safety_reviewer": "red",
               "human": "yellow", "nutrition": "blue", "progress_analyst": "bright_blue",
               "scheduler": "bright_magenta"}
KIND_LABEL = {"plan": "PLAN ", "route": "ROUTE", "tool": "TOOL ", "llm": "LLM  ", "message": "MSG  ",
              "decision": "DECIDE", "human": "HUMAN", "validator": "CHECK", "error": "ERROR", "info": "info "}


def print_event(ev: TraceEvent) -> None:
    style = AGENT_STYLE.get(ev.agent, "white")
    label = KIND_LABEL.get(ev.kind, ev.kind)
    kind_style = "bold red" if ev.kind == "error" else "dim"
    console.print(f"[dim]{ev.ts}[/] [{style}]{ev.agent:<16}[/] [{kind_style}]{label:<6}[/] {escape(ev.text)}")


# ---------------------------------------------------------------- rendering
def render_program(values: dict) -> None:
    from fitpilot.tools import exercises as exlib

    program = values.get("program")
    if program is None:
        return
    for s in program.sessions:
        t = Table(title=f"{s.name} - {s.day.upper()} (~{s.est_minutes:.0f} min)", title_justify="left",
                  show_header=True, header_style="bold")
        for col in ("Exercise", "Role", "Sets x reps", "RIR", "Rest"):
            t.add_column(col)
        for e in s.exercises:
            info = exlib.get(e.exercise_id) or {"name": e.exercise_id}
            rest = e.rest_seconds or (150 if e.role == "main" else 75)
            t.add_row(info["name"], e.role, f"{e.sets} x {e.rep_low}-{e.rep_high}", str(e.rir), f"{rest}s")
        console.print(t)
    weeks = "\n".join(f"Week {w.week}: {w.focus}" for w in program.weeks)
    console.print(Panel(f"{escape(program.rationale)}\n\n{escape(weeks)}",
                        title=f"Plan v{program.version} ({program.split_id})"
                              + (" [fallback]" if program.degraded else "")))


def render_nutrition(values: dict) -> None:
    plan = values.get("nutrition")
    if plan is None:
        return
    t = plan.targets
    console.print(Panel(
        f"{t.kcal} kcal/day ({t.adjustment_pct:+.0f}% of an estimated {t.tdee} kcal maintenance; "
        f"{'loss' if t.weekly_change_kg < 0 else 'change'} about {abs(t.weekly_change_kg)} kg/week)\n"
        f"Protein {t.protein_g} g ({t.protein_g_per_kg} g/kg), fat {t.fat_g} g, carbs {t.carbs_g} g\n"
        f"Training days used for the estimate: {plan.training_days}\n\n{escape(plan.rationale)}",
        title=f"Nutrition v{plan.version}" + (" [fallback]" if plan.degraded else ""), border_style="blue"))
    table = Table(title="Example day (portions scaled by code)", title_justify="left", header_style="bold")
    for col in ("Meal", "Food", "Grams", "kcal", "Protein g"):
        table.add_column(col)
    for m in plan.meals:
        for i, x in enumerate(m.items):
            table.add_row(m.name if i == 0 else "", x.name, f"{x.grams:.0f}", f"{x.kcal:.0f}", f"{x.protein_g:.0f}")
    d = plan.day_totals
    table.add_row("[bold]Total[/]", "", "", f"[bold]{d['kcal']:.0f}[/]", f"[bold]{d['protein_g']:.0f}[/]")
    console.print(table)
    if plan.tips:
        console.print("Tips: " + escape(" | ".join(plan.tips)))
    console.print("[dim]Food values are approximate (hand-entered, USDA-style per 100 g).[/]")


def render_sources(values: dict) -> None:
    from fitpilot.rag.store import get_retriever

    cites = []
    for key in ("program", "nutrition"):
        art = values.get(key)
        if art is not None:
            cites += [(key, c) for c in art.citations]
    for key in ("program", "nutrition"):
        art = values.get(key)
        if art is not None and art.retrieval_error:
            console.print(f"[yellow]{key}: sources unavailable for this version ({escape(art.retrieval_error)}); "
                          "it follows FitPilot's coded playbook and safety rules only.[/]")
    if not cites:
        return
    try:
        docs = get_retriever().docs
    except Exception:
        docs = {}
    t = Table(title="Why: sources behind the decisions", title_justify="left", header_style="bold")
    for col in ("Decision", "Source", "Claim"):
        t.add_column(col)
    for _, c in cites:
        doc = docs.get(c.source_id)
        src = f"{c.source_id}\n[dim]{doc.url}[/]" if doc else c.source_id
        t.add_row(c.decision, src, escape(c.claim[:110]))
    console.print(t)


def render_plan(values: dict) -> None:
    render_program(values)
    render_nutrition(values)
    render_sources(values)


def render_tasks(values: dict) -> None:
    t = Table(title="Task graph", title_justify="left", header_style="bold")
    for col in ("Task", "Owner", "Status", "Depends on", "Reason"):
        t.add_column(col)
    colors = {"done": "green", "cancelled": "dim", "failed": "red", "pending": "white", "in_progress": "yellow",
              "waiting_human": "yellow"}
    for task in values.get("tasks", []):
        t.add_row(task.id, task.owner, f"[{colors.get(task.status, 'white')}]{task.status}[/]",
                  ", ".join(task.depends_on), escape(task.reason[:60]))
    console.print(t)


def render_pending(p: dict) -> None:
    title = "FitPilot asks" if p["kind"] == "question" else "Approval needed"
    console.print(Panel(escape(p["text"]), title=title, border_style="yellow"))


def ask_human(p: dict, values: dict):
    if p["kind"] == "question":
        return console.input("[bold]You:[/] ").strip() or "I'm not sure"
    if "calendar" in p.get("topics", []):
        while True:
            choice = console.input("[bold]Write these to your calendar: approve (a), other times (e) or "
                                   "keep my calendar out of it (r)?[/] ").strip().lower()
            if choice in {"a", "approve"}:
                return {"decision": "approve", "comment": ""}
            if choice in {"e", "edit"}:
                return {"decision": "edit", "comment": console.input("When suits you (e.g. 'mornings at 7:00')? ")}
            if choice in {"r", "reject"}:
                return {"decision": "reject", "comment": ""}
    render_plan(values)
    while True:
        choice = console.input("[bold]Approve (a), edit (e) or reject (r)?[/] ").strip().lower()
        if choice in {"a", "approve"}:
            return {"decision": "approve", "comment": ""}
        if choice in {"e", "edit"}:
            return {"decision": "edit", "comment": console.input("What should change? ").strip()}
        if choice in {"r", "reject"}:
            return {"decision": "reject", "comment": console.input("Why / what instead? (optional) ").strip()}


# ---------------------------------------------------------------- commands
def cmd_smoke(_args) -> int:
    from langchain_core.messages import HumanMessage
    from langchain_core.tools import tool
    from pydantic import BaseModel

    from fitpilot.agents.base import structured_call
    from fitpilot.core.llm import LLMError, get_llm
    from fitpilot.tools import calculators, exercises

    class Pong(BaseModel):
        message: str
        number: int

    @tool
    def add(a: int, b: int) -> int:
        """Add two integers."""
        return a + b

    ok = True
    try:
        llm = get_llm()
        console.print(f"LLM: [bold]{llm.name}[/]")
        pong = structured_call(llm, "smoke", "Reply briefly.", "Say hello and give the number 4.", Pong)
        console.print(f"[green]structured output OK[/]: {pong.model_dump()}")
        ai = llm.with_tools("smoke", [HumanMessage("Use the add tool to add 2 and 3.")], [add])
        if ai.tool_calls:
            console.print(f"[green]tool calling OK[/]: {ai.tool_calls[0]['name']}({ai.tool_calls[0]['args']})")
        else:
            console.print(f"[yellow]model answered without calling the tool[/]: {escape(str(ai.content)[:100])}")
    except LLMError as exc:
        ok = False
        console.print(f"[bold red]LLM check failed[/]: {escape(str(exc))}")
    res = exercises.search(pattern="squat", equipment={"dumbbell", "bodyweight"}, exclude_tags=["deep_knee_flexion"])
    console.print(f"exercise_search(squat, dumbbells, knee-safe): {[r['id'] for r in res['results']]}")
    console.print(f"training_calculator e1rm(100 kg x 5) = {calculators.epley_1rm(100, 5)} kg")
    return 0 if ok else 1


def cmd_chat(args) -> int:
    from fitpilot.core.llm import get_llm
    from fitpilot.graph import sqlite_checkpointer
    from fitpilot.runner import Runner
    from fitpilot.sim.persona_user import PersonaUser, load_persona

    if args.flaw:
        import os
        os.environ["FITPILOT_DEMO_FLAW"] = "overlong_session"
    user_id = args.user or (args.persona.upper() if args.persona else "demo")
    sink = (lambda ev: None) if args.quiet else print_event
    runner = Runner(user_id, sqlite_checkpointer(), on_event=sink)
    llm = get_llm()
    if hasattr(llm, "on_wait"):
        llm.on_wait = lambda s, why: console.print(f"[dim]... waiting {s:.0f}s ({why})[/]")
    persona = PersonaUser(load_persona(args.persona)) if args.persona else None
    if args.new or persona:
        runner.reset()
    console.print(Panel(f"user: {user_id}   LLM: {get_llm().name}" + (f"   persona: {args.persona}" if persona else ""),
                        title="FitPilot", border_style="magenta"))

    pending = runner.pending()
    if pending is None:
        if persona:
            first = persona.opening
            console.print(f"[bold]You (persona):[/] {escape(first)}")
        else:
            prompt = "What would you like to change? " if runner.exists() else "What's your fitness goal? "
            first = console.input(f"[bold]{prompt}[/]").strip()
            if not first:
                return 0
        pending = runner.send(first)

    turns = 0
    while True:
        while pending is not None:
            turns += 1
            if persona and turns > 40:
                console.print("[bold red]Persona run stopped after 40 turns (possible loop).[/]")
                return 1
            render_pending(pending)
            if persona:
                if pending["kind"] == "approval" and "calendar" not in pending.get("topics", []):
                    render_program(runner.values)
                answer = persona.answer(pending)
                console.print(f"[bold]You (persona):[/] {escape(str(answer))}")
            else:
                answer = ask_human(pending, runner.values)
            pending = runner.resume(answer)
        values = runner.values
        for msg in values.get("chat", [])[-3:]:
            if msg.role == "assistant" and msg.agent in {"safety_reviewer", "planner"}:
                console.print(Panel(escape(msg.text), border_style="cyan"))
        render_tasks(values)
        if values.get("status") == "approved":
            render_plan(values)
        usage = get_llm().usage
        console.print(f"[dim]status={values.get('status')}  LLM calls this run={usage.calls} {usage.by_agent}  "
                      f"tokens in={usage.input_tokens} out={usage.output_tokens} cache_hits={usage.cache_hits}  "
                      f"trace: data/traces/{user_id}.jsonl[/]")
        if persona:
            return 0
        text = console.input("[bold]You (Enter to quit):[/] ").strip()
        if not text:
            return 0
        pending = runner.send(text)


def cmd_show(args) -> int:
    from fitpilot.graph import sqlite_checkpointer
    from fitpilot.runner import Runner

    runner = Runner(args.user, sqlite_checkpointer(), save_trace=False)
    values = runner.values
    if not values:
        console.print(f"No saved run for user '{args.user}'.")
        return 1
    console.print(Panel(escape(values["profile"].model_dump_json(indent=1, exclude_none=True)), title="Profile"))
    render_tasks(values)
    render_plan(values)
    return 0


def cmd_ingest(args) -> int:
    from fitpilot.rag.store import Retriever, build_dense_index

    r = Retriever(dense=False)
    console.print(f"Knowledge base: {len(r.docs)} documents, {len(r.chunks)} chunks "
                  f"({sum(not d.verified for d in r.docs.values())} still marked verified: false).")
    console.print("Building the embedding index in vectorstore/ (first run downloads the ~80 MB "
                  "all-MiniLM-L6-v2 ONNX model)...")
    n, fp = build_dense_index(r)
    console.print(f"Indexed {n} chunks (fingerprint {fp}). Retrieval now runs hybrid: BM25 + embeddings.")
    return 0


def cmd_rag_eval(args) -> int:
    import json

    from fitpilot.core.config import DATA_DIR
    from fitpilot.rag.eval import evaluate, load_questions
    from fitpilot.rag.store import Retriever

    questions = load_questions()
    results = [evaluate(Retriever(dense=False), questions, args.k)]
    hybrid = Retriever(dense=True)
    if hybrid.dense is not None:
        results.append(evaluate(hybrid, questions, args.k))
    else:
        console.print(f"[dim]Embedding index {hybrid.dense_status}; evaluating BM25 only.[/]")
    t = Table(title=f"Retrieval evaluation ({len(questions)} questions, document level)", header_style="bold")
    for col in ("Retriever", "hit@1", "hit@3", f"hit@{args.k}", "MRR"):
        t.add_column(col)
    for r in results:
        t.add_row(r["mode"], str(r["hit@1"]), str(r["hit@3"]), str(r[f"hit@{args.k}"]), str(r["mrr"]))
    console.print(t)
    for r in results:
        for row in r["rows"]:
            if row["rank"] != 1:
                console.print(f"[dim]{r['mode']}: rank {row['rank']} for '{row['question']}' -> {row['retrieved'][:3]}[/]")
    out = DATA_DIR / "eval" / "rag_eval.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=1), encoding="utf-8")
    console.print(f"saved {out}")
    return 0


def render_versions(values: dict) -> None:
    approved = values.get("approved_version")
    t = Table(title="Program versions", title_justify="left", header_style="bold", show_lines=True)
    for col in ("v", "from week", "why", "what changed"):
        t.add_column(col)
    for b in values.get("program_history") or []:
        mark = " (in effect)" if b.version == approved else ""
        t.add_row(f"{b.version}{mark}", str(b.current_week), escape(b.reason or ("initial plan" if b.version == 1 else "revised before approval")),
                  escape("\n".join(b.diff) or "-"))
    console.print(t)
    nh = values.get("nutrition_history") or []
    if len(nh) > 1 or any(n.reason for n in nh):
        t = Table(title="Nutrition versions", title_justify="left", header_style="bold")
        for col in ("v", "kcal", "protein g", "why", "what changed"):
            t.add_column(col)
        for n in nh:
            t.add_row(str(n.version), str(n.targets.kcal), str(n.targets.protein_g), escape(n.reason or "initial plan"),
                      escape("; ".join(n.diff) or "-"))
        console.print(t)


def render_progress(user_id: str) -> None:
    from fitpilot.progress import analytics
    from fitpilot.progress.store import get_store
    from fitpilot.tools import exercises as exlib

    st = get_store()
    trend = analytics.e1rm_by_week(st.sets(user_id))
    adh = analytics.adherence(st.sessions(user_id))
    weeks = sorted(adh)
    t = Table(title="Logged progress (best e1RM per loaded main lift, kg)", title_justify="left", header_style="bold")
    t.add_column("")
    for w in weeks:
        t.add_column(f"wk {w}", justify="right")
    for lift, by_week in trend.items():
        t.add_row((exlib.get(lift) or {"name": lift})["name"], *[f"{by_week[w]:.1f}" if w in by_week else "-" for w in weeks])
    t.add_row("[dim]sessions done[/]", *[f"{adh[w]:.0%}" for w in weeks])
    console.print(t)


def render_calendar(user_id: str, values: dict) -> None:
    from datetime import datetime

    from fitpilot.tools.calendar import get_calendar

    events = get_calendar().events(user_id, kind="session")
    if not events:
        sync = "off (the user said no)" if values.get("calendar_sync") is False else "no sessions written"
        console.print(f"[dim]Calendar: {sync}.[/]")
        return
    t = Table(title=f"Calendar (mock): {len(events)} sessions, matches plan v{values.get('calendar_version')}",
              title_justify="left", header_style="bold")
    for col in ("When", "Session"):
        t.add_column(col)
    for e in events[:8]:
        t.add_row(datetime.fromisoformat(e["start"]).strftime("%a %d %b %H:%M") + f"-{e['end'][-5:]}", e["title"])
    if len(events) > 8:
        t.add_row("...", f"{len(events) - 8} more")
    console.print(t)


def cmd_export(args) -> int:
    from fitpilot import exports
    from fitpilot.graph import sqlite_checkpointer
    from fitpilot.runner import Runner

    values = Runner(args.user, sqlite_checkpointer(), save_trace=False).values
    if not values or not values.get("program"):
        console.print(f"No plan saved for user '{args.user}'.")
        return 1
    for kind, path in exports.export_all(args.user, values).items():
        console.print(f"exported {kind}: {path}")
    return 0


def cmd_compact(_args) -> int:
    from fitpilot.graph import compact_checkpoints

    before, after = compact_checkpoints()
    console.print(f"data/checkpoints.db: {before / 1e6:,.1f} MB -> {after / 1e6:,.1f} MB "
                  "(each user's latest checkpoint kept; nothing a run can resume from was removed)")
    return 0


def cmd_simulate(args) -> int:
    from fitpilot.core import clock
    from fitpilot.core.llm import get_llm
    from fitpilot.graph import memory_checkpointer, sqlite_checkpointer
    from fitpilot.progress.simulate import run_simulation
    from fitpilot.progress.store import LogStore
    from fitpilot.tools.calendar import MockCalendar

    sink = (lambda ev: None) if args.quiet else print_event

    def on_event(day, ev):
        console.rule(f"[bold]{day.isoformat()} ({clock.weekday_code(day)}) week {ev.get('week')}: {ev['type']}[/]")
        if ev.get("text"):
            console.print(f"[bold]User (persona):[/] {escape(ev['text'])}")

    def on_answer(pending, answer):
        if not args.quiet:
            render_pending(pending)
            console.print(f"[bold]You (persona):[/] {escape(str(answer))}")

    llm = get_llm()
    console.print(Panel(f"persona: {args.persona}   events: {args.events}   weeks: {args.weeks}   LLM: {llm.name}",
                        title="FitPilot simulation", border_style="magenta"))
    store = None if args.save else LogStore(":memory:")
    calendar = None if args.save else MockCalendar(":memory:")
    cp = sqlite_checkpointer() if args.save else memory_checkpointer()
    res = run_simulation(args.persona.upper(), args.events, weeks=args.weeks, checkpointer=cp, on_trace=sink,
                         on_event=on_event, store=store, seed=args.seed, save_trace=args.save,
                         on_answer=on_answer, calendar=calendar)
    values = res.values
    console.rule("[bold]Result[/]")
    for msg in values.get("chat", []):
        if msg.role == "assistant" and msg.agent in {"progress_analyst", "safety_reviewer", "program_designer"}:
            console.print(f"[{AGENT_STYLE.get(msg.agent, 'white')}]{msg.agent}[/]: {escape(msg.text)}")
    render_versions(values)
    if res.days:
        render_progress(res.user_id)
    render_calendar(res.user_id, values)
    if args.save:
        from fitpilot import exports
        for kind, path in exports.export_all(res.user_id, values).items():
            console.print(f"exported {kind}: {path}")
    usage = llm.usage
    console.print(f"[dim]user={res.user_id} days simulated={res.days} events={len(res.events)} "
                  f"status={values.get('status')} stopped={res.stopped}  LLM calls={usage.calls} "
                  f"tokens in={usage.input_tokens} out={usage.output_tokens}[/]")
    return 0


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(prog="fitpilot", description="FitPilot multi-agent coach")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("smoke", help="check the LLM key and tools")
    chat = sub.add_parser("chat", help="talk to FitPilot")
    chat.add_argument("--user", help="user / thread id (default: demo, or the persona id)")
    chat.add_argument("--persona", help="simulate a user from data/personas (e.g. P02)")
    chat.add_argument("--new", action="store_true", help="forget this user's saved run first")
    chat.add_argument("--quiet", action="store_true", help="hide the live agent trace")
    chat.add_argument("--flaw", action="store_true", help="demo: make draft v1 too long to show the review loop")
    show = sub.add_parser("show", help="print a saved user's profile, tasks and plan")
    show.add_argument("--user", default="demo")
    sub.add_parser("ingest", help="build the embedding index of the knowledge base")
    rag = sub.add_parser("rag-eval", help="evaluate retrieval (hit@k, MRR)")
    rag.add_argument("--k", type=int, default=5)
    sim = sub.add_parser("simulate", help="onboard a persona, then simulate weeks of logs and scripted events")
    sim.add_argument("persona", help="persona id, e.g. P02")
    sim.add_argument("--events", default="E1", help="event script in eval/event_scripts (E1, E2, E3)")
    sim.add_argument("--weeks", type=int, default=4)
    sim.add_argument("--seed", type=int, default=42)
    sim.add_argument("--save", action="store_true", help="keep logs, checkpoints and trace in data/ (default: in memory)")
    sim.add_argument("--quiet", action="store_true", help="hide the live agent trace")
    sub.add_parser("compact", help="shrink the checkpoint database (keeps each user's latest checkpoint)")
    exp = sub.add_parser("export", help="write a saved user's plan (Markdown, JSON) and sessions (.ics)")
    exp.add_argument("--user", default="demo")
    args = parser.parse_args(argv)
    return {"smoke": cmd_smoke, "chat": cmd_chat, "show": cmd_show, "ingest": cmd_ingest,
            "rag-eval": cmd_rag_eval, "simulate": cmd_simulate, "export": cmd_export,
            "compact": cmd_compact}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
