# FitPilot — Revised Blueprint (v2)

This replaces the build plan in `FitPilot - Project Blueprint and 7-Day Build Plan.pdf` (v1).
The problem, users, scope and safety principles of v1 are unchanged. What changed and why is
logged one item at a time in [DECISIONS.md](DECISIONS.md); this file is the current plan.

## 1. Goal in one paragraph

FitPilot is a multi-agent fitness, nutrition and recovery coach for healthy adults. It turns a
vague request into a reviewed 4-week training block and nutrition plan, asks for approval,
schedules sessions (mock calendar by default), reads what the user actually did, and re-plans
when something changes (missed session, travel, pain, poor recovery, plateau). Safety and maths
are plain, tested Python; the LLM understands, chooses and explains, but never overrides a rule.

Out of scope (referred to a professional, no plan): under 18, a flagged readiness answer,
pregnancy, rehabilitation, chronic medical conditions, eating disorders.

## 2. Requirement map

| # | THA-3 requirement | How FitPilot meets it | Milestone |
|---|---|---|---|
| 1 | Requirement understanding | Intake LLM extracts a `UserProfile` from free text; **code** lists missing fields (which depend on the tasks in the plan) and conflicts (e.g. 5 sessions, 3 free days); the user is asked grouped follow-ups, then confirms a summary | M1 |
| 2 | RAG | Chroma over ~20 hand-written guideline / science / nutrition / safety / playbook docs, MMR retrieval, citations are doc ids that **code verifies** were actually retrieved (rule R11) | M2 |
| 3 | Multi-agent | 6 LLM agents with distinct jobs, exchanging **typed messages** (revise requests, load summaries, adaptation proposals) through the shared state; the Safety Reviewer can block and send work back | M1–M3 |
| 4 | Tool calling | ~8 tools; agents run a bounded tool-calling loop and choose which tools to call; guardrail tools are forced by code | M1–M4 |
| 5 | Planning & execution | Planner LLM proposes a **task graph** (and patches to it on events); a code validator enforces invariants; a code dispatcher runs ready tasks by priority and tracks status | M1, M3 |
| 6 | Human-in-the-loop | LangGraph `interrupt()` gates: plan approval, adaptation approval, calendar write; approve / edit / reject; free-text feedback becomes events | M1, M4 |
| 7 | Evaluation | 10 personas × 3 modes (chatbot, fixed workflow, FitPilot), scenarios S1–S9 incl. tool faults and conflicting information, RAG hit@5 / MRR, limitations | M6 |

## 3. Architecture

**Pattern:** supervisor + shared state ("blackboard") + plan-and-execute with validated plan patches.

```
             ┌───────────── Planner (supervisor) ──────────────┐
 user ─────▶ │ LLM: propose task-graph patch  → code: validate │
             │ code: mark ready tasks, pick next by priority   │
             └──┬──────┬──────────┬──────────┬────────┬──────┬─┘
                ▼      ▼          ▼          ▼        ▼      ▼
            Intake  Program   Nutrition   Safety   Progress  Human gate
                    Designer   Coach      Reviewer Analyst   (interrupt)
                │      │          │          │        │        │
                └──────┴── shared state: profile, tasks, inbox, program, trace ──┘
                                       tools ▲ (exercise_search, calculators,
                                               retrieve_knowledge, safety_check, ...)
```

### 3.1 Agents

| Agent | Job | Typical messages it sends |
|---|---|---|
| Planner | Decomposes the goal or an event into tasks from a fixed catalogue; re-plans on events | — (writes the task graph) |
| Intake | Extracts profile from free text, collects readiness answers, confirms summary | `clarification_needed` |
| Program Designer | Chooses split and exercises (only from `exercise_search` results), sets/reps/RIR within playbook ranges; revises on request | `training_load` → Nutrition |
| Nutrition Coach (M2) | Energy and protein targets via calculator, meals from food data, grocery list | `conflict` → Planner (e.g. cannot meet protein on diet) |
| Safety Reviewer | Runs the rule engine (code), decides approve / revise / refer, routes each violation to the agent that owns it, explains | `revise_request` → Designer / Nutrition |
| Progress Analyst (M3) | Weekly analytics, proposes adaptations allowed by the policy, with evidence | `adaptation_proposal` → Designer / Nutrition |

The **Scheduler** (M4) is a code step, not an agent: free-slot finding and calendar writes have
no judgement worth an LLM call.

### 3.2 Planning and execution

- **Task catalogue** (code): each task type has an owner, priority and *required predecessors*.
- **Planner LLM** returns a `PlanPatch` (tasks to add with reasons and dependencies, tasks to cancel).
  Example: "just a workout plan, no diet stuff" → no `plan_nutrition` task.
- **Validator** (code) rejects unknown task types and cycles, and *adds* any task an invariant
  requires (e.g. `review_plan` before `approve_plan`; `screen_readiness` before any design;
  calendar writes only after `approve_calendar`). Additions are written to the trace.
- **Dispatcher** (code) marks tasks ready when dependencies are done, routes the highest-priority
  ready task to its owner. Max 2 revisions per artefact, then the user is asked.
- **Fallback:** if the Planner LLM fails, a default template plan is used and the trace says so.

### 3.3 Shared state (LangGraph `TypedDict`, Pydantic records)

`profile`, `intake` (missing fields, conflicts, confirmed), `tasks`, `current_task`, `inbox`
(typed agent messages), `program` (+ versions), `nutrition`, `review`, `pending` (question or
approval for the human gate), `chat`, `events`, `trace` (append-only), `status`, `clock`.
Checkpointed in SQLite (`data/checkpoints.db`) with an explicit deserialisation allowlist.

## 4. Tools

| Tool | Purpose | Backed by | Approval |
|---|---|---|---|
| `exercise_search` | Exercises filtered by pattern, equipment, excluded joint tags | `data/exercises.yaml` (hand-tagged) | No |
| `training_calculator` | e1RM (Epley), session minutes, weekly sets per muscle | code | No |
| `energy_calculator` (M2) | BMR (Mifflin–St Jeor), TDEE, goal target, protein range, floors | code | No |
| `food_lookup` (M2) | Macros per 100 g | local USDA-derived table | No |
| `retrieve_knowledge` (M2) | MMR top-k chunks with doc ids | Chroma | No |
| `safety_check` | Rules R1–R13 | `config/safety_rules.yaml` + code | No (forced) |
| `progress_analytics` + `log_store` (M3) | Adherence, e1RM trend, plateaus, recovery score, weight trend | SQLite + pandas | No |
| `calendar` (M4) | free_slots / create / move / delete | mock (SQLite + `.ics`), Google optional | **Yes** for writes |
| `export_plan` (M4) | `.ics` + Markdown plan and grocery list | code | No |

Every tool returns `{"ok": bool, "error": str | None, ...}` and never raises. `FAULT_INJECT`
(comma-separated tool names) makes a tool fail on purpose.

## 5. RAG

- ~20 Markdown docs in `knowledge_base/` (guideline, training_science, nutrition, safety,
  playbook), front matter `id, title, url, doc_type, publisher, year`, own-words summaries.
- Chunk on headers, then ~220 tokens with 40 overlap (MiniLM reads at most 256 word-pieces).
- Chroma persistent collection, Chroma's ONNX all-MiniLM-L6-v2 (no torch).
- Retrieval: top-20 by similarity, then our own MMR to top-5, optional `doc_type` filter.
- Citations: `[doc-id]`; R11 rejects a required decision without a citation or with an id
  that was not retrieved in that run.
- Evaluation: 12 questions → hit@5 and MRR.

## 6. Safety rules (code, tested)

R1 readiness flag → refer · R2 under 18 → refer · R3 out-of-scope condition (LLM-extracted +
keyword backstop) → refer · R4 exercise tag vs injury → revise · R5 session over time limit →
revise · R6 more days than available / same muscles hard on consecutive days → revise · R7
weekly sets per muscle over cap → revise · R8 energy floor / max deficit → cap · R9 max weekly
weight change → cap · R10 pain report → remove now, red flags refer · R11 citations → revise ·
R12 avoided food → revise · **R13 (new)** exercise exists in library and fits equipment → revise.

## 7. Stack and layout

Python 3.12 (uv), LangGraph 1.x, langchain-core, Gemini or Groq free tier (configurable),
Pydantic 2, Chroma, SQLite, pandas, Streamlit (one page, tabs), Plotly, icalendar, rich, pytest.

```
config/        settings.yaml, safety_rules.yaml
data/          exercises.yaml, playbook.yaml, personas/, foods.csv (M2)
fitpilot/
  core/        config, llm, state, trace, clock
  planning/    catalog, validator, dispatcher
  agents/      base (tool loop), planner, intake, designer, reviewer, nutrition, analyst
  safety/      rules
  tools/       exercises, calculators, (foods, knowledge, analytics, calendar, export)
  rag/         ingest, retriever (M2)
  graph.py  cli.py  prompts/*.md
knowledge_base/  app/  eval/  tests/  docs/
```

## 8. Milestones (each ends runnable and committed)

| # | Delivers | Demo command |
|---|---|---|
| M0 | Scaffold, LLM layer (rate-limited, scripted fake for tests), smoke test | `uv run fitpilot smoke` |
| M1 | Thin slice: Planner + task graph, Intake follow-ups/conflicts, Designer with tools, rule engine R1–R7, R13, Reviewer revise loop, plan-approval interrupt, live trace, resume | `uv run fitpilot chat` / `--persona P02` |
| M2 | RAG + citations (R11), Nutrition Coach (R8, R9, R12), RAG eval | `uv run fitpilot chat --persona P09` |
| M3 | Simulator + clock, analytics, policy, Progress Analyst, event re-planning, versions + diffs, R10 | `uv run fitpilot simulate P02 --events E1` |
| M4 | Scheduler, mock calendar + `.ics`, calendar gate, faults + recovery, exports | `FAULT_INJECT=... uv run fitpilot simulate ...` |
| M5 | Streamlit UI incl. live trace and task-graph view | `uv run streamlit run app/streamlit_app.py` |
| M6 | Baselines, scenarios S1–S9, results + figures | `uv run python -m eval.run --all` |
| M7 | README, architecture diagram, viva notes, report material | fresh clone |

Cut order if time runs short: Google Calendar backend → Plotly polish → CSV import → B1/B2 on
all 10 personas (keep 5). Never cut: Safety Reviewer, citations, approval gates, scenarios.

## 9. Evaluation (M6)

Same as v1 §10 plus **S9 Conflicting information** (two sources disagree on a range, or the
user's statement contradicts their logs → the priority rule picks safely and notes it). Free-tier
note: evaluation records LLM calls/tokens per run, caps calls per run, and reports nondeterminism.
