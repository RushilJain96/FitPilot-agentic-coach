# FitPilot

A multi-agent fitness, nutrition and recovery coach built for THA-3 (Intro to LLMs).
FitPilot turns a vague request ("I want to get fit") into a safety-reviewed 4-week training
block. It asks follow-up questions, resolves conflicts, lets the user approve, edit or reject
the plan, and re-plans when the user gives feedback. The whole agentic process is printed as a
live trace.

> FitPilot is a general-wellness tool for healthy adults. It is not medical advice. Anyone
> under 18, pregnant, in rehabilitation, or with a chronic medical condition or eating
> disorder is referred to a professional instead of getting a plan.

**Status: milestone M1 (thin end-to-end slice).** See [docs/BLUEPRINT_v2.md](docs/BLUEPRINT_v2.md)
for the plan and [docs/DECISIONS.md](docs/DECISIONS.md) for every design decision.

## What works now (M1)

| Requirement | Where to see it |
|---|---|
| Requirement understanding | Intake asks grouped follow-ups, detects conflicts (e.g. 5 sessions vs 3 free days), runs a readiness screen, confirms a summary |
| Multi-agent | Planner, Intake, Program Designer and Safety Reviewer exchange typed messages (`MSG` lines in the trace) |
| Tool calling | The Designer chooses `exercise_search` / `training_calculator` calls; the Reviewer runs `safety_check` |
| Planning & re-planning | Task graph proposed by the Planner LLM, validated by code (`CHECK` lines), re-planned on review failures and user feedback |
| Human-in-the-loop | LangGraph `interrupt()` for every question and for plan approval (approve / edit / reject); runs resume from a SQLite checkpoint |
| Safety in code | Rules R1–R7 and R13 in `fitpilot/safety/rules.py`, each unit-tested |

RAG with citations and nutrition (M2), the progress loop (M3), the calendar (M4), the UI (M5)
and the evaluation (M6) come next.

## Setup

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```powershell
uv sync
```

```powershell
Copy-Item .env.example .env
```

Then edit `.env`. Set `LLM_PROVIDER` (`gemini` or `groq`), `LLM_MODEL`, and the matching free
API key (`GOOGLE_API_KEY` or `GROQ_API_KEY`). `.env` is git-ignored.

Check that the key, structured output and tool calling all work:

```powershell
uv run fitpilot smoke
```

No key yet? Every command also runs offline with a scripted stand-in LLM:
`$env:LLM_PROVIDER="fake"` (PowerShell). It is deterministic and spends no quota. It is not
"smart", so use it for demos of the control flow and for tests.

## Run

Talk to FitPilot yourself (it resumes where you left off; `--new` starts over):

```powershell
uv run fitpilot chat --new
```

Let a synthetic persona answer (see `data/personas/`). The `--flaw` flag makes draft v1 too long
on purpose, so you can watch the Safety Reviewer send it back:

```powershell
uv run fitpilot chat --persona P06 --flaw
```

Useful personas: **P06** (schedule conflict), **P02** (knee issue, then edits the plan),
**P07** (shoulder issue), **P03** (bands only, 30 minutes), **P10** (readiness flag, referred).

Inspect a saved run:

```powershell
uv run fitpilot show --user P06
```

Each run's trace is also written to `data/traces/<user>.jsonl`.

## Tests

```powershell
uv run pytest
```

The tests cover:
- every safety rule (one passing and one failing case);
- the calculators and tools;
- the task-graph validator;
- the intake logic;
- full agent runs on the scripted LLM: follow-ups, conflicts, the review loop, referral, edit
  and re-plan, LLM failure fallback, an invented exercise caught by R13, and resume from a checkpoint.

## Project layout

```
config/            settings.yaml (limits + sources), safety_rules.yaml
data/              exercises.yaml (hand-tagged library), playbook.yaml, personas/
fitpilot/
  core/            config, llm (Gemini/Groq/fake + rate limit + budget), state, trace
  planning/        tasks.py: task catalogue, validator (invariants), dispatcher
  agents/          planner, intake, designer, reviewer, human gate, base tool loop
  safety/          rules.py: rule engine
  tools/           exercise_search, training_calculator
  sim/             scripted LLM, persona user
  prompts/         one system prompt per agent
  graph.py         LangGraph wiring + SQLite checkpointer
  runner.py        start / resume a user's run (CLI, tests, later the UI)
  cli.py
tests/
docs/              BLUEPRINT_v2.md, DECISIONS.md, VIVA_NOTES.md
```

## Acknowledgements

- [LangGraph](https://github.com/langchain-ai/langgraph) and LangChain Core (MIT)
- Google Gemini / Groq APIs (free tier)
- [rich](https://github.com/Textualize/rich) (MIT) and pydantic (MIT)
- The readiness questions are paraphrased in the spirit of the PAR-Q+ screening tool.
