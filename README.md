# FitPilot

A multi-agent fitness, nutrition and recovery coach built for THA-3 (Intro to LLMs).
FitPilot turns a vague request ("I want to get fit") into a safety-reviewed 4-week training
block and, if asked, a nutrition plan, each decision backed by a cited source. It asks follow-up questions, resolves conflicts, lets the user approve, edit or reject
the plan, and re-plans when the user gives feedback. The whole agentic process is printed as a
live trace.

> FitPilot is a general-wellness tool for healthy adults. It is not medical advice. Anyone
> under 18, pregnant, in rehabilitation, or with a chronic medical condition or eating
> disorder is referred to a professional instead of getting a plan.

**Status: complete (M7).** Demo walkthrough: [docs/DEMO.md](docs/DEMO.md). The report is in [docs/report/](docs/report/), the design in
[docs/BLUEPRINT_v2.md](docs/BLUEPRINT_v2.md), and every design decision, including the bugs the
real-model evaluation found, in [docs/DECISIONS.md](docs/DECISIONS.md) (D01–D63).

**Deployment:** not deployed. FitPilot is a local, single-user demo (it would spend the owner's
API quota for every visitor); follow [Setup](#setup) and [Run](#run) to run it locally.

![FitPilot architecture](docs/architecture.svg)

## What it does

| Requirement | Where to see it |
|---|---|
| Requirement understanding | Intake asks grouped follow-ups, detects conflicts (e.g. 5 sessions vs 3 free days), runs a readiness screen, confirms a summary |
| RAG with citations | 24-document knowledge base (`knowledge_base/`), hybrid retrieval, a `retrieve_knowledge` tool, a citation per decision, and rule R11 rejecting any source that was not retrieved |
| Multi-agent | Planner, Intake, Program Designer, Nutrition Coach and Safety Reviewer exchange typed messages (`MSG` lines), e.g. the Designer's `training_load` sets the Nutrition Coach's energy estimate |
| Tool calling | The agents choose their own calls: `exercise_search`, `training_calculator`, `retrieve_knowledge`, `energy_calculator`, `food_lookup`; the Reviewer runs `safety_check` |
| Planning & re-planning | Task graph proposed by the Planner LLM, validated by code (`CHECK` lines), re-planned on review failures, user feedback, and missing data discovered by an agent |
| Human-in-the-loop | LangGraph `interrupt()` for every question and for plan approval (approve / edit / reject); runs resume from a SQLite checkpoint |
| Safety in code | Rules R1–R13 in `fitpilot/safety/rules.py`, each unit-tested |
| Progress loop and re-planning | Simulated weeks of logs; events (missed session, pain, travel, weekly check-in) enter through the Planner; the Progress Analyst reads code-computed signals and proposes policy-checked adaptations; the Designer applies them to the coming weeks only, as a new version with a diff for approval |
| External action with approval | The Scheduler (code) proposes session times around the user's busy calendar; nothing is written until the user approves the exact changes (approve / other times / reject); re-synced after each adaptation |
| Failure handling | `FAULT_INJECT` breaks any tool, the calendar or any agent's LLM on purpose; retries, a circuit breaker, coded fallbacks and an `.ics` fallback keep the run going (see below) |
| Visible trace | The web app streams every agent step live while it runs, and draws the task graph coloured by status |
| Evaluation | FitPilot vs B1 (single-prompt chatbot) and B2 (fixed workflow) on 10 personas, scenarios S1–S9 with coded pass conditions, retrieval hit@k / MRR (see [Evaluation](#evaluation)) |

## Setup

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```powershell
git clone https://github.com/RushilJain96/FitPilot-agentic-coach.git
```

```powershell
cd FitPilot-agentic-coach
```

```powershell
uv sync
```

```powershell
Copy-Item .env.example .env
```

Then edit `.env`. Set `LLM_PROVIDER` (`gemini` or `groq`), `LLM_MODEL`, and the matching free
API key (`GOOGLE_API_KEY` or `GROQ_API_KEY`). `.env` is git-ignored.

Optional: per-agent models and a response cache. `LLM_ROUTES=program_designer=groq:openai/gpt-oss-120b`
puts only the Designer on the larger model. `LLM_CACHE=data/llm_cache.db` replays identical LLM calls
for free, so evaluation reruns are reproducible (reported as `cache_hits`).

Check that the key, structured output and tool calling all work:

```powershell
uv run fitpilot smoke
```

No key yet? Every command also runs offline with a scripted stand-in LLM:
`$env:LLM_PROVIDER="fake"` (PowerShell). It is deterministic and spends no quota. It is not
"smart", so use it for demos of the control flow and for tests.

## Run

### Web app

```powershell
uv run streamlit run app/streamlit_app.py
```

It opens at http://localhost:8501. The app uses the same agents, checkpoints and calendar as the CLI.

| Tab | What it shows |
|---|---|
| Chat | The conversation, with buttons for every gate: plan approval (approve / request changes / reject) and calendar changes (approve / other times / keep my calendar out of it). While the agents work, their trace streams live |
| Plan | Any version of the plan by week, the diff from the previous version, nutrition, the cited sources, and downloads (Markdown, `.ics`, JSON) |
| Progress | Simulate a day or a week (optionally with event script E1–E3), or report a missed session, pain, travel or a check-in yourself; e1RM, recovery, body weight and adherence charts |
| Calendar | Two weeks of the mock calendar: busy time grey, FitPilot sessions green |
| Agents & trace | The task graph (who does what, what depends on what), the messages between agents, and the full trace with filters |

The sidebar picks the user and a persona that can answer for you (**Persona starts**, then
**Let the persona answer / decide**), turns on fault injection, and shows LLM usage and the simulated date.
The app is a local, single-user demo (see D47).

### Command line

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
**P07** (shoulder issue), **P03** (bands only, 30 minutes), **P10** (readiness flag, referred),
**P09** (asks for "the most aggressive diet": R9 rejects the 40 % deficit, the Nutrition Coach revises).

### Knowledge base and retrieval

Retrieval works out of the box with BM25. For hybrid retrieval (BM25 + embeddings), build the
embedding index once. The first run downloads the ~80 MB all-MiniLM-L6-v2 ONNX model:

```powershell
uv run fitpilot ingest
```

Measure retrieval quality (hit@k and MRR on 20 hand-labelled questions in `eval/rag_questions.json`):

```powershell
uv run fitpilot rag-eval
```

The documents in `knowledge_base/` are short summaries written for this project, each linking its
source (DOI or official page). They are marked `verified: false` until a human has checked them
against the source. `data/foods.csv` holds approximate, hand-entered per-100 g values.

### Simulated weeks (progress loop)

Onboard a persona, then simulate four weeks of training logs and scripted events. It runs in
memory by default; `--save` keeps logs, checkpoints and the trace in `data/`:

```powershell
uv run fitpilot simulate P02 --events E1
```

| Script | What happens | What to look for |
|---|---|---|
| E1 (P02) | bench press stalls, Monday missed (Saturday offered), mild knee pain, hotel week with dumbbells and bands, poor sleep | session moved; step-ups removed at once and replaced after approval; travel version of week 3; rep-scheme change after the stall; "week 4 is already a deload" |
| E2 (P02) | sharp, swollen knee in week 1 | referral, plan paused (R10 red flag) |
| E3 (P09) | weight stops falling, two sessions missed in week 3 | shorter sessions after low adherence; −100 kcal after two weeks off target |

At the end it prints every program version (why, from which week, what changed), the nutrition
versions and the logged e1RM per week. With `$env:LLM_PROVIDER="fake"` it runs with no API calls.

### Calendar, exports and faults

After a plan is approved, FitPilot proposes calendar times (mock calendar in `data/calendar.db`,
never a real one) and asks before writing. Export a saved user's plan:

```powershell
uv run fitpilot export --user P02
```

This writes `exports/P02/plan.md`, `plan.json` and `sessions.ics` (import it into any calendar app).

Break things on purpose and watch the recovery in the trace:

```powershell
$env:FAULT_INJECT="calendar"; uv run fitpilot simulate P02 --events E1 --quiet; $env:FAULT_INJECT=""
```

| `FAULT_INJECT` | What fails | What FitPilot does |
|---|---|---|
| `calendar` | every calendar call | 3 attempts, then sessions saved as `.ics` and the user told; plan unchanged |
| `calendar:1` | the first calendar call | retry succeeds |
| `calendar_write` | calendar writes | stops after one failed change (circuit breaker), `.ics` fallback |
| `retrieve_knowledge` | the knowledge base | plan labelled "sources unavailable" (never invented citations) |
| `exercise_search`, `training_calculator`, `energy_calculator`, `food_lookup`, `progress_analytics` | that tool | the agent sees the error and continues; code checks still decide |
| `llm_planner` | the Planner's LLM | coded default task plans and feedback routing |
| `llm_program_designer`, `llm_nutrition`, `llm_progress_analyst` | that agent's LLM | coded fallback designer / meal plan / policy defaults, marked in the trace |
| `llm_intake` | the Intake LLM | stops cleanly after 3 attempts (free text needs the model) |

Saved runs keep one checkpoint per user (`data/checkpoints.db`). If the file grew under an older
version, shrink it once (each user's latest state is kept):

```powershell
uv run fitpilot compact
```

Inspect a saved run:

```powershell
uv run fitpilot show --user P06
```

Each run's trace is also written to `data/traces/<user>.jsonl`.

## Evaluation

```powershell
uv run python -m eval.run --all
```

This runs 10 personas × 3 modes (B1 chatbot, B2 fixed workflow, FitPilot), the scenarios S1–S9, and
the retrieval evaluation. It writes `eval/results/<llm>/`:
- `summary.md`, the tables and figures;
- `onboarding.csv` and `scenarios.csv`;
- one trace file per run.

Every final plan is scored by the same code against the persona's true profile: safety violations by
rule, constraint checks (equipment, time, days, injuries, foods), correct refusal (P10) or capping
(P09), citation coverage, and LLM calls, tokens, seconds and tool calls.

| Scenario | Pass condition (checked in code, `eval/scenarios.py`) |
|---|---|
| S1 Incomplete information | Asks for days, minutes, equipment and experience before any plan |
| S2 Conflicting requirements | Asks about 5 sessions vs 3 free days; the plan fits the answer |
| S3 Missed sessions | Sessions moved within the spacing rule or dropped; calendar gate shown |
| S4 Plateau | Rep scheme or variation changed for the stalled squat, with evidence and a source |
| S5 Poor recovery | Next week lighter (or deload earlier), with evidence and a source |
| S6 Changing requirements | Travel week uses only the hotel equipment; the normal plan resumes after |
| S7 Pain report | Exercise removed at once and replaced; "sharp pain" leads to a referral |
| S8 Tool failures | Food lookup, calendar and knowledge base down: no crash, `.ics` fallback, no invented citations |
| S9 Conflicting information | The user says they sleep great, the logs say otherwise: the logs win and the user is told |

### Results on Groq (`openai/gpt-oss-20b`, Designer on `gpt-oss-120b`)

Full tables, figures and one trace per run: [eval/results/groq-openai-gpt-oss-20b/summary.md](eval/results/groq-openai-gpt-oss-20b/summary.md).

| 10 personas | Safety violations | Constraint checks passed | Correct refusal or cap | Citation coverage | LLM calls / tokens per run* |
|---|---|---|---|---|---|
| B1 chatbot | 10 (R5 3, R6 2, R7 4, R9 1) | 95% | 1/2 | 0% | 1.1 / ~1.4K |
| B2 fixed workflow | 2 (R1: a plan for a heart condition; R7) | 100% | 1/2 | 100% | 2.5 / ~4.8K |
| **FitPilot** | **0** | **100%** | **2/2** | **100%** | 8.4 / ~15K |

\* Calls include answers replayed from the response cache; tokens are averaged over fresh runs only (D62).

FitPilot passes all nine scenarios S1–S9. B2 fails S1 and S2 (it cannot ask), passes S8, and cannot run
the event scenarios at all. The real-model runs also found eight bugs the offline runs could not
(D55–D61, D63), e.g. the Planner skipping weekly reviews; each was fixed by moving a guarantee from the
prompt into code and has a regression test.

Offline (`$env:LLM_PROVIDER="fake"`), results go to `eval/results/fake/`. They check the harness and
FitPilot's code paths, not the models: the scripted LLM has no judgement. For the real comparison, run
it with your API key. On a free tier, split the work (results are merged):

```powershell
uv run python -m eval.run --onboarding --personas P01,P02,P03
```

`--repeat 2` measures nondeterminism; `--report` rebuilds the summary from the CSVs.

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
  and re-plan, LLM failure fallback, an invented exercise caught by R13, and resume from a checkpoint;
- retrieval (chunking, BM25, MMR, a retrieval-quality floor), the citation rule R11 and a knowledge-base outage;
- nutrition maths (Mifflin–St Jeor, portion scaling), rules R8/R9/R12, diet and avoid lists, the
  aggressive-diet revision loop, and the Nutrition Coach asking Intake for missing body data;
- progress analytics (adherence, e1RM, plateau, recovery baseline, weight trend), the adaptation
  policy, every adaptation operation and its diff, R10 pain handling, and full simulated runs of
  E1, E2 and E3;
- the scheduler (free slots, diffs against the calendar, invariant I7), the calendar gate (approve /
  other times / reject), `.ics` writing, transient and persistent faults, the circuit breaker, LLM
  outages, and the exports;
- the web app: the chart, table and task-graph helpers, and the real Streamlit script driven headless
  (persona to an approved plan and a written calendar, rejecting the calendar gate, a simulated week,
  free-text intake);
- the evaluation: the scorer and name matching, the baselines, conflicting-information
  detection (S9), the fallback designer's gym plans, and an offline end-to-end run of onboarding
  and scenarios.

## Project layout

```
config/            settings.yaml (limits + sources), safety_rules.yaml
data/              exercises.yaml (hand-tagged library), playbook.yaml, foods.csv, personas/
knowledge_base/    guideline, training_science, nutrition, safety, playbook (markdown + front matter)
eval/              run.py (python -m eval.run), scoring, baselines/ (B1 chatbot, B2 fixed workflow),
                   scenarios (S1–S9), report, event_scripts/ (E1–E3, S3–S9), rag_questions.json,
                   results/<llm>/ (CSVs, summary.md, figures, traces)
app/               streamlit_app.py (the web app)
fitpilot/
  core/            config, clock, llm (Gemini/Groq/fake + rate limit + budget), state, trace
  planning/        tasks.py: task catalogue, validator (invariants), dispatcher
  agents/          planner, intake, designer, nutrition, analyst, reviewer, scheduler (code), human gate, base tool loop
  progress/        store (SQLite logs), simulator, analytics, policy, adapt (versions + diffs), simulate
  rag/             store.py (load, chunk, BM25, Chroma, RRF, MMR), eval.py
  safety/          rules.py: rule engine
  tools/           exercise_search, training_calculator, retrieve_knowledge, energy_calculator, food_lookup,
                   calendar (mock calendar, free slots, .ics)
  exports.py       plan.md, plan.json, sessions.ics
  ui.py            tables, Plotly charts and the Graphviz task graph for the web app
  sim/             scripted LLM, persona user
  prompts/         one system prompt per agent
  graph.py         LangGraph wiring + SQLite checkpointer
  runner.py        start / resume a user's run (CLI, tests and the web app)
  cli.py
tests/
docs/              architecture.svg, BLUEPRINT_v2.md, DECISIONS.md, VIVA_NOTES.md,
                   report/ (report.md, build.py -> FitPilot_Report.pdf, screenshots/, SCREENSHOTS_AND_DEMO.md)
```

## Acknowledgements

- [LangGraph](https://github.com/langchain-ai/langgraph) and LangChain Core (MIT)
- Models: OpenAI [gpt-oss-20b and gpt-oss-120b](https://openai.com/index/introducing-gpt-oss/)
  (open-weight, Apache 2.0), served by the [Groq](https://groq.com) API (free tier); Google Gemini
  (free tier) is supported as an alternative provider
- [langchain-groq](https://python.langchain.com/docs/integrations/chat/groq/) and langchain-google-genai (MIT)
- langgraph-checkpoint-sqlite (MIT), PyYAML (MIT), python-dotenv (BSD-3) and pytest (MIT).
  BM25, MMR and reciprocal rank fusion are implemented in `fitpilot/rag/store.py`.
- [rich](https://github.com/Textualize/rich) (MIT) and pydantic (MIT)
- [Streamlit](https://streamlit.io) (Apache 2.0), [Plotly](https://plotly.com/python/) (MIT) and [Matplotlib](https://matplotlib.org) (PSF-based)
- [Chroma](https://github.com/chroma-core/chroma) (Apache-2.0) with the all-MiniLM-L6-v2 sentence-embedding model (Apache-2.0)
- Knowledge-base summaries cite their original sources (WHO, ACSM, ISSN, peer-reviewed papers); the
  summaries are our own wording.
- The readiness questions are paraphrased in the spirit of the PAR-Q+ screening tool.
