# Design decisions (deviations from the v1 blueprint)

Each entry: what the blueprint (v1 PDF) said, what we did instead, and why.
The current plan is [BLUEPRINT_v2.md](BLUEPRINT_v2.md).

### D01 — Six agents, Scheduler becomes code
- **Blueprint:** 7 LLM agents incl. a Scheduler agent.
- **We did:** 6 LLM agents (Planner, Intake, Program Designer, Nutrition Coach, Safety Reviewer, Progress Analyst); scheduling is a plain code step.
- **Why:** finding free slots and writing events has no judgement an LLM adds; an "agent" that only calls deterministic code is the "different prompts" pattern the brief warns against. Fewer, deeper agents are easier to build in 7 days and to defend.

### D02 — Planner = LLM plan patches + code validator + code dispatcher
- **Blueprint:** Planner "keeps a task graph" and routes; whether the LLM or code decides was unspecified.
- **We did:** the Planner LLM proposes which tasks are needed (from a fixed catalogue) and why; code validates invariants (review before approval, approval before calendar writes, referral stops everything) and runs the highest-priority ready task.
- **Why:** pure code would be a predefined workflow (fails requirement 5); a pure LLM router can skip safety steps or loop. "LLM decides *what*, code guarantees a safe *order*."

### D03 — Typed inter-agent messages on top of the shared state
- **Blueprint:** agents communicate only by reading/writing state fields.
- **We did:** kept the shared state, and added an `inbox` of typed `AgentMessage`s (`revise_request`, `training_load`, `adaptation_proposal`, `conflict`).
- **Why:** the brief says agents must collaborate and exchange information; explicit messages make that exchange visible in the trace and testable, while agents still never call each other directly.

### D04 — Forced guardrail calls vs agent-chosen tool calls
- **Blueprint:** "agents decide when to call tools; the graph hard-codes none", but also "every plan passes safety_check".
- **We did:** `safety_check` and citation validation are always run by code; search, retrieval, calculators and analytics are chosen by the agents in a bounded tool-calling loop.
- **Why:** the two v1 statements contradict each other. Safety must not depend on the LLM remembering to check.

### D05 — LLM chooses, code expands the 4-week block
- **Blueprint:** Designer outputs the full training block; smaller schemas only as a fallback.
- **We did:** the LLM picks the split, exercises (from search results) and base sets/reps/RIR within playbook ranges; code expands weeks 1–4 (progression + deload) and computes session time.
- **Why:** a 4-week JSON is the most likely LLM failure, costs many tokens on a free tier, and progression is arithmetic that belongs in tested code.

### D06 — Intake: LLM extracts, code decides what is missing
- **Blueprint:** Intake LLM lists missing fields and asks one question per field.
- **We did:** the LLM extracts fields and ambiguities; code computes missing fields and conflicts and builds one grouped follow-up. Required fields depend on the task graph (nutrition fields only if a nutrition task is planned).
- **Why:** "is this field missing?" is deterministic and testable; grouping questions halves the number of turns and LLM calls; tying required fields to planned tasks is genuine Planner–Intake collaboration.

### D07 — `interrupt()` from the first milestone, one human node
- **Blueprint:** terminal `ask_user()` on Day 2, rewritten to `interrupt()` on Day 5.
- **We did:** every question and approval goes through one `human` graph node using `interrupt()` from M1; the CLI simply resumes the graph with the answer.
- **Why:** avoids doing the same work twice, gives resume-after-crash for free, and keeps LLM calls out of the node that pauses (code before `interrupt()` re-runs on resume).

### D08 — Hand-tagged exercise library, not in the RAG index
- **Blueprint:** ~800 exercises from free-exercise-db, also indexed in Chroma as markdown files.
- **We did:** ~60 hand-curated exercises with joint tags in `data/exercises.yaml`, served by the structured `exercise_search` tool only.
- **Why:** the v1 safety rule already says only tagged exercises are eligible for injured users (and lists this as its fallback); 800 near-identical exercise docs would drown the ~20 guideline docs in retrieval results.

### D09 — Smaller chunks, ONNX embeddings, own MMR
- **Blueprint:** ~600-token chunks, sentence-transformers on CPU.
- **We did:** ~220-token chunks; Chroma's built-in ONNX all-MiniLM-L6-v2; MMR implemented in ~15 lines.
- **Why:** MiniLM only reads 256 word-pieces, so 600-token chunks are silently truncated; ONNX avoids a 2 GB torch install; our own MMR is easy to explain in the viva.

### D10 — Stable document ids as citations, verified in code
- **Blueprint:** `[S1]…[S5]` numbers plus a per-user source registry in SQLite.
- **We did:** cite stable doc ids (e.g. `[acsm-progression-2009]`); R11 checks every cited id was actually retrieved in that run.
- **Why:** simpler, already stable across weeks, and it catches invented citations — the v1 design only checked that *a* citation was present.

### D11 — Fewer external dependencies
- **Blueprint:** Tavily web search, live USDA API, Apple Health import, WeasyPrint PDF.
- **We did:** dropped web search and Apple Health; nutrition uses a local USDA-derived table; exports are `.ics` + Markdown.
- **Why:** each key is a setup and failure point; web search works against "no unsupported claims"; WeasyPrint needs the GTK runtime on Windows; Apple Health is not needed for any requirement.

### D12 — Free-tier LLM, provider-agnostic, scripted LLM for tests
- **Blueprint:** configurable provider, no rate-limit plan.
- **We did:** `LLM_PROVIDER` = gemini | groq | fake, with a client-side rate limiter, retries, a per-run call budget, and a scripted fake LLM that drives all graph tests.
- **Why:** the project runs on a free API key; tests must not spend quota and must be deterministic.

### D13 — Python 3.12 + uv + pyproject
- **Blueprint:** Python 3.11, `requirements.txt`.
- **We did:** Python 3.12 (installed on the dev machine), `uv` with `pyproject.toml` and a lock file; `uv run fitpilot ...` entry point.
- **Why:** reproducible installs with one command; no reason to install an older Python.

### D14 — Readiness screen is a Safety Reviewer task
- **Blueprint:** Intake runs the readiness screen and the referral.
- **We did:** Intake only collects the answers; a `screen_readiness` task owned by the Safety Reviewer applies R1–R3 before any design task may start.
- **Why:** keeps every safety verdict in one agent backed by the rule engine, and makes "no plan for out-of-scope users" a task-graph invariant rather than a prompt instruction.

### D15 — New rule R13 and a keyword backstop for R3
- **Blueprint:** R1–R12.
- **We did:** added R13 (exercise must exist in the library and use only available equipment); R3 also scans the raw user text for out-of-scope keywords.
- **Why:** R13 catches invented exercises (a known LLM failure) in code; the keyword scan means a referral does not depend only on LLM extraction.

### D16 — Scenario S9: conflicting information
- **Blueprint:** S1–S8 (S2 covers conflicting *requirements*).
- **We did:** added S9: sources disagree on a range, or the user's statement contradicts their logs.
- **Why:** the brief names "conflicting information" explicitly.

### D17 — Single-page Streamlit, no background thread
- **Blueprint:** multi-page app, graph in a background thread streaming into session state.
- **We did:** one page with tabs; each button press calls the graph synchronously and resumes from the checkpoint.
- **Why:** the checkpointer already holds the run between interactions; threads in Streamlit are the riskiest part of v1's UI plan.

### D18 — Milestones instead of fixed days
- **Blueprint:** Day 1–7 plan, foundations first, agents from Day 2.
- **We did:** M0–M7, starting with a thin end-to-end slice (M1) that already touches requirements 1, 3, 4, 5 and 6.
- **Why:** a working demo exists from day 2 onward, and later milestones deepen it instead of integrating everything at the end.

### D19 — Checkpoint deserialisation allowlist
- **Blueprint:** `SqliteSaver` with defaults.
- **We did:** the checkpointer's serialiser gets an explicit allowlist of our state classes.
- **Why:** LangGraph 1.x warns that deserialising unregistered classes will be blocked; an allowlist is also the secure choice (a checkpoint file cannot make us build arbitrary objects).

## Decisions made while building M1

### D20 — Offline scripted LLM (`LLM_PROVIDER=fake`)
- **Blueprint:** no offline mode; Ollama suggested for development.
- **We did:** a regex/fallback-based stand-in LLM that implements the same interface as the real client.
- **Why:** tests and demos of the control flow must run without spending free-tier quota, and with fixed outputs. It is clearly labelled as not intelligent; real runs use Gemini or Groq.

### D21 — Deterministic simulated users for personas
- **Blueprint:** `--persona` mode "answers from the persona file" (method unspecified).
- **We did:** `PersonaUser` builds the answer text from templates (per missing field, per conflict, per approval script). The text still goes through the Intake LLM like a real reply.
- **Why:** an LLM-simulated user would double the LLM calls and make evaluation runs non-reproducible.

### D22 — Code fallback designer with volume trimming
- **Blueprint:** if the LLM fails, "retry once, then a clear fallback message".
- **We did:** after the retry, a deterministic designer builds the plan from the playbook (first safe search hit per slot), trims to the time limit and to the weekly volume cap. The plan is marked `degraded` and the trace says so.
- **Why:** on a free tier, a quota error mid-run is likely. The user still gets a reviewed plan instead of a dead end. The first test run showed the plain playbook template could exceed the beginner glute cap, so trimming is built in.

### D23 — R5 reports one violation per session
- **Blueprint:** R5 "estimated session minutes exceed the limit".
- **We did:** R5 checks every week but reports each session once, at its longest week.
- **Why:** the first run produced 12 near-identical violations (3 sessions × 4 weeks). That flooded the revise request and the trace.

### D24 — Out-of-scope answers end intake immediately
- **Blueprint:** intake finishes, then screening.
- **We did:** as soon as a readiness "yes", a medical condition or an age under 18 is extracted, Intake hands over to the readiness screen. No more questions, no summary to confirm.
- **Why:** asking someone with a heart condition to confirm their equipment list before referring them is pointless and unkind.

### D25 — The revision counter resets when the user gives new direction
- **Blueprint:** "after 2 failed revisions the Planner shows the user the conflict and asks how to proceed".
- **We did:** after an escalation (or any new user feedback), the revision counter resets to 0.
- **Why:** without the reset, every answer from the user re-escalated immediately, which looped forever. Our first persona run caught this.

## Decisions made while moving to a real model (Groq free tier)

### D26 — Groq model and JSON-schema structured output
- **Blueprint:** "an API model" with `with_structured_output()`.
- **We did:** Groq `openai/gpt-oss-120b` (Llama 3.3 70B is no longer offered on this key). Structured output uses Groq's native `json_schema` mode, not LangChain's default forced tool call. `reasoning_effort=low` by default.
- **Why:** gpt-oss answered in plain text when a tool call was forced (HTTP 400). Its hidden reasoning was more than half of all tokens, and tokens are the scarce free-tier resource.

### D27 — Batched exercise search and a compact final call
- **Blueprint:** `exercise_search(muscle, equipment, pattern, ...)` for one pattern.
- **We did:** `exercise_search(patterns=[...])` returns results for many slots in one call. After the tool loop, the agent's final structured answer is a fresh call with the task plus a compact log of the tool results, not the replayed tool-call history.
- **Why:** gpt-oss made one call per round and ran out of rounds. Replaying tool history after tools are unbound was rejected by Groq. The compact log also cut the tokens of revision calls (one hit a 413 "request too large").

### D28 — Rate-limit-aware LLM client
- **Blueprint:** none (no rate-limit plan).
- **We did:**
  - a sliding 60-second token budget (`LLM_TOKENS_PER_MINUTE`) that waits before a call would exceed it;
  - per-minute 429s wait exactly the time the provider reports;
  - daily-limit 429s fail at once with a clear message;
  - malformed tool calls rejected by the provider are fed back to the model instead of aborting;
  - Intake counts LLM failures separately and stops cleanly after 3;
  - the Planner cancels the whole chain of tasks behind a failed one.
- **Why:** the free key allows 8,000 tokens per minute and 200,000 tokens per day. Every one of these failures happened in real runs.

### D29 — The Designer checks its own volume before review
- **Blueprint:** the Safety Reviewer catches volume problems (R7).
- **We did:** the Designer is told the weekly cap and the week-3 margin, and uses `training_calculator(op="weekly_volume")` to check its draft before answering. R7 still decides.
- **Why:** without the cap, gpt-oss needed two review loops (19 calls, ~72k tokens) to discover it. Self-checking with a tool is the agentic behaviour we want; the rule engine remains the authority.

### D30 — Per-agent model routing and a response cache
- **Blueprint:** one model for every agent.
- **We did:** `LLM_ROUTES` maps an agent to `provider:model` (e.g. the Designer on `gpt-oss-120b`, everyone else on `gpt-oss-20b` or Gemini). All clients share one usage counter and call budget. `LLM_CACHE=data/llm_cache.db` records answers keyed by model + prompt + schema and replays them.
- **Why:** testing used up the 200k tokens/day of the large model. Only the Designer needs the strong model. The cache makes evaluation reruns free and reproducible (a replayed run is reported as cache hits, not hidden).

## M2 decisions (RAG, citations, nutrition)

### D31 — Hybrid retrieval: own BM25 + optional embeddings, RRF and MMR
- **Blueprint:** Chroma with sentence-transformer embeddings, top-k similarity search.
- **We did:** BM25 (own ~30 lines) always on; Chroma + ONNX all-MiniLM-L6-v2 is added when `fitpilot ingest` has built `vectorstore/`. The two rankings are merged with Reciprocal Rank Fusion, then MMR picks diverse results. Chunks follow `##` sections (≈220 tokens max, 40 overlap), each prefixed with its document title.
- **Why:** exact terms ("RIR", "Mifflin") favour BM25 and paraphrases favour embeddings. BM25 needs no model download, so tests and offline runs never fail on a missing model. ONNX avoids pulling in PyTorch. Measured with `fitpilot rag-eval`.

### D32 — Citations are per decision and checked by code (R11)
- **Blueprint:** "the answer cites its sources".
- **We did:** `Citation{decision, source_id, claim}`. Programs must cite split, volume, rep_range, effort, progression and deload; nutrition plans must cite energy_target and protein_target. The tool logs every id it returned. R11 rejects ids that were not retrieved in this run or do not exist, and flags any required decision without a citation. If the knowledge base is down, the plan is shown labelled "sources unavailable" (it still passed every safety rule); an invented citation is never allowed.
- **Why:** "no unsupported claims" has to be checkable. An LLM can format a plausible DOI, so we check against the retrieval log, not the model's word.

### D33 — Nutrition numbers come from code; the LLM makes choices
- **Blueprint:** the Nutrition agent computes targets and writes meals.
- **We did:** the LLM returns only `adjustment_pct`, `protein_g_per_kg` and foods with rough portions. Code computes Mifflin–St Jeor × an activity factor from the training days, the macros, the scaled portions (protein foods → protein target, the rest → energy target) and the grocery list. R8 (floor 1,200/1,500 kcal), R9 (≤25 % deficit, ≤1 % body weight per week) and R12 (protein 1.4–2.2 g/kg, day within ±10 %, diet and avoid list) check the result.
- **Why:** LLMs are unreliable at arithmetic, and these numbers are safety-relevant. `energy_calculator` reports the same limits as warnings, so a good model corrects itself before review.

### D34 — Agents collaborate through messages and can re-plan
- **Blueprint:** agents run in a fixed order.
- **We did:**
  - The Designer sends the Nutrition Coach a `training_load` message (sessions per week, minutes), which sets the activity factor. Invariant I4 makes nutrition wait for an open program task.
  - When body data is missing (e.g. meals requested after the training plan was approved), the Nutrition Coach adds a `gather_requirements` task and waits, instead of guessing.
  - One review covers both plans. Each violation goes to its owner (`revise_program` / `revise_nutrition`).
- **Why:** this is real information exchange and dynamic re-planning, and both show up in the trace.

### D35 — Hand-curated food table instead of the USDA download
- **Blueprint:** USDA FoodData Central.
- **We did:** `data/foods.csv`, 47 common foods with rounded, approximate per-100 g values, a diet class and allergen tags. The CLI labels the values as approximate.
- **Why:** no download or API key was approved, and lookup has to work offline. It can be swapped for the USDA data later without changing the tool's interface.

## M3 decisions (progress loop, events, adaptive re-planning)

### D36 — Simulated time, a SQLite log store and seeded event scripts
- **Blueprint:** "the user logs workouts and wellness; the system adapts weekly".
- **We did:**
  - `core/clock.py` is the only source of "today"; the simulator sets it.
  - Logs go to SQLite (`data/fitpilot.db`): sessions, sets (weight, reps, RIR), daily wellness and events.
  - `LogSimulator` writes four weeks of plausible logs for a persona from a seeded random generator. It follows the program version in effect each day.
  - YAML scripts in `eval/event_scripts/` (E1–E3) add the scenario: a stalled lift, a missed session, pain, travel, poor sleep, a weight stall, low adherence.
  - `fitpilot simulate P02 --events E1` drives onboarding and then every simulated day through the same graph.
- **Why:** nobody can log four real weeks before the deadline. Seeded scripts make every scenario reproducible, in tests and in the viva.

### D37 — Analytics and the adaptation policy are code; the LLM chooses and explains
- **Blueprint:** the Progress Analyst reads the logs and suggests changes.
- **We did:**
  - `progress/analytics.py` computes adherence, the weekly best e1RM per loaded main lift, recovery against the user's own 14-day baseline, and the 7-day-average weight trend. From these it produces typed signals: plateau, low_recovery, low_adherence, weight_off_target, on_track.
  - A policy table (`progress/policy.py`) lists the adaptations each signal allows. Examples: a plateau allows a rep-scheme change or a variation swap, never a calorie cut; low recovery allows less volume or an earlier deload, never more work.
  - The Analyst LLM calls `progress_analytics` and `retrieve_knowledge`, chooses among the allowed options and explains them. `policy.validate` drops anything else, including calorie changes above 150 kcal.
- **Detector design, measured** (150 seeds, P02, simulated logs):
  - A one-week comparison with a 1 % margin flagged **9 %** of *progressing* lifts and caught only 64 % of stalled ones. Each set's e1RM is accurate only to about weight/30 (whole reps), plus about 1 % day-to-day variation.
  - We use margin 0 (this week's best below the previous best). That flags **1 %** of progressing lifts. It catches 72 % of slipping stalls at the first check-in and 98 % a week later.
  - A perfectly flat stall is caught only about 32 % of the time after one week. This is a stated limitation.
- **Other detector rules:**
  - Deload, reduced and travel weeks are not compared.
  - When recovery is low in the same week, plateau flags are set aside, because a dip during poor sleep is fatigue.
  - Bodyweight and band exercises are not judged, since their e1RM is meaningless.
- **Why:** the thresholds are safety- and quality-relevant and must be testable. The LLM adds the part code is bad at: choosing between valid options and explaining them to the user.

### D38 — Adaptations are code operations on future weeks, with versions and diffs
- **Blueprint:** the Designer regenerates the plan.
- **We did:**
  - The Designer applies adaptations with code (`progress/adapt.py`): change_rep_scheme, swap_variation, reduce_volume, deload_forward, shorten_sessions, drop_session, move_session, travel_week, fill_slots, adjust_calories.
  - They act on a copy of the block from the current week on. `current_week` and `days_done` mark history, which is never edited. `cap_volume` keeps every coming week under the R7 cap after swaps or fills.
  - Each new version gets a reason and a code-computed diff ("Week 2: 'Upper A' moved mon -> sat"). The diff is reviewed by the rule engine and shown in the approval prompt.
  - If the reviewer rejects an adapted version, the Designer repairs it in code instead of rebuilding the block. A user-requested rebuild keeps the weeks already lived.
  - No change means no new version, and the user is told why (for example, "week 4 is already a deload").
  - In the last week of the block, program changes are left for the next block; calorie changes still apply.
- **Why:**
  - Regenerating a whole block mid-way throws away the user's history and costs a large LLM call.
  - During testing, a travel week broke the volume cap, and the regenerate path then silently undid the missed-session move and the travel week. Code operations make each change small, explainable and checkable.

### D39 — Pain (R10): remove at once, refer on red flags, approve the replacement
- **Blueprint:** every plan change needs user approval.
- **We did:**
  - A pain report adds a `screen_pain` task first (invariant I6).
  - If the report contains a red flag (sharp, swelling, numbness, worsening, lasting days, …), the user is referred and the plan is paused.
  - Otherwise the painful exercise (and anything tagged unsafe for that area) is removed from every coming session **immediately, without waiting for approval**. The removed ids are stored, and R10 stops them coming back.
  - The Designer's replacement then goes through review and approval as usual.
- **Why:** removing an exercise is the safe default; asking "may I stop making you do the thing that hurts?" is not a real choice. The approval gate still covers what is *added*. This is the one deliberate exception to "every change is approved".

### D40 — Safety rules judge only the coming weeks
- **Blueprint:** rules check the plan.
- **We did:** `active_weeks` and `active_sessions` skip the weeks before `current_week` and the days of the current week that are already done. R4, R5, R6, R7, R10 and R13 use them. R6 (rest days) also respects extra days the user offered and travel weeks.
- **Why:** a session done on Monday cannot be fixed on Wednesday. Without this, R10 flagged the step-ups the user had already done before reporting pain.

### D41 — Events enter through the Planner
- **Blueprint:** a weekly cron job runs the analyst.
- **We did:** every simulated event (missed session, pain, travel, weekly check-in) is sent to the graph as `event`. The Planner LLM proposes the tasks (for example `screen_pain` then `adapt_program`); the task validator checks them; a coded default patch is used if the LLM fails. The Planner forwards the event to the owners as a message.
- **Why:** this is the re-planning requirement, done properly. The same entry point serves the scheduler (M4) and the UI (M5).

## M4 decisions (calendar, faults, exports)

### D42 — The Scheduler is code, and every calendar write is approved first
- **Blueprint:** a calendar tool with approval for writes; the Scheduler is a code step.
- **We did:**
  - After a plan version is approved, the human gate adds `schedule_sessions`. Invariant I7 then adds a fresh `approve_calendar` gate and a `write_calendar` task after it, so a write can never reuse an older approval.
  - The Scheduler finds, for each coming session, the free slot closest to the preferred time (default 18:00, between 06:00 and 21:30) around the user's busy events. It compares this with the calendar and proposes only the differences: create, move, change length, or delete. Past events are never touched.
  - The gate shows each change and why ("at 19:30 instead of 18:00 (busy: Spanish class)").
    - **Edit** takes a time in plain words ("mornings at 7:00"; parsed by code) and re-proposes.
    - **Reject** turns calendar sync off and writes nothing.
  - After each adaptation the calendar is synced again (the missed Monday moves to Saturday). When nothing changed, no gate is shown.
- **Why:** writing to someone's calendar is the external side effect the brief says needs approval. Finding a free slot is arithmetic, not judgement, so an LLM would add cost and risk and nothing else.

### D43 — A mock calendar instead of Google Calendar
- **Blueprint:** mock by default, Google optional.
- **We did:** a SQLite mock (`data/calendar.db`) with the same operations a real calendar API has (free_slots / create / move / delete). Personas carry their busy times (`calendar_busy`; default 09:00–17:30 work on weekdays). Google Calendar is not implemented.
- **Why:** Google needs OAuth on the user's account, which we were not to set up without asking, and the evaluation must never touch a real calendar. The scheduler only depends on the tool interface, so a Google client could replace the mock later.

### D44 — .ics files and plan exports written by our own code
- **Blueprint:** `icalendar` library; Markdown plan and grocery list.
- **We did:** `to_ics` writes RFC 5545 by hand (~30 lines): CRLF line endings, escaping, 75-octet line folding that never splits a UTF-8 character, floating local times. A small reader is used by the tests to round-trip it. `fitpilot export` writes `plan.md` (profile, every week, plan changes, nutrition, grocery list, sources, disclaimer), `plan.json` and `sessions.ics` to `exports/<user>/` (git-ignored).
- **Why:** one less dependency for a few lines of well-specified text. Local files are not an external action, so they need no approval.

### D45 — Fault injection covers tools, the calendar and every LLM role
- **Blueprint:** `FAULT_INJECT` makes a tool fail.
- **We did:**
  - **Fault names:** `FAULT_INJECT` takes a tool name (persistent outage), `name:N` (only the first N calls fail, a transient fault), `calendar_write` (reads work, writes fail), and `llm` / `llm_<agent>` (that agent's LLM is down).
  - **Calendar recovery:** calendar calls are retried twice. After that the sessions are exported to `.ics` and the user is told; the plan itself is unaffected. A circuit breaker stops writing after the first change has used up its retries.
  - **Planner fallback:** when the Planner LLM fails on user feedback, coded routing revises the plan the feedback is about. Before this, an edit was silently dropped.
- **Measured** (`P02/E1` and `P09/E3`, 4 simulated weeks): every tool fault, the calendar faults and an LLM outage of the Planner, Designer, Nutrition Coach or Progress Analyst all finish the 4 weeks with an approved plan.
- **Known limit:** an Intake LLM outage stops onboarding cleanly after 3 attempts, because understanding free text needs the model.
- **Why:** robustness has to be demonstrable on demand, not claimed.

### D46 — One checkpoint per user, saved only when a run pauses or ends
- **Blueprint:** SQLite checkpointer (default settings).
- **Found:** `data/checkpoints.db` had grown to 5.7 GB, of which 4 MB was live data.
  - LangGraph saves a full copy of the state (trace, chat, plan history) after every node: one 4-week simulation wrote 110 checkpoints and 14 MB.
  - The older copies are never read, because FitPilot only resumes the latest.
  - Deleting a user's rows (reset) left free pages that SQLite does not give back.
- **We did:**
  - `durability="exit"`: one checkpoint is written when the run pauses at an interrupt or ends. A crash mid-run leaves the previous checkpoint, so each run is all-or-nothing.
  - `CompactSqliteSaver.prune` keeps only each user's latest checkpoint and its writes after every run.
  - New files use incremental auto-vacuum, so freed pages are released.
  - `fitpilot compact` converts an existing file. It shrank a copy of the 5.7 GB file to 0.33 MB with every user's state unchanged.
- **Safety of pruning:** LangGraph leaves `prune` unimplemented because of `DeltaChannel` state, whose latest checkpoint is rebuilt from older ones. Our state has no DeltaChannel; every channel stores its full value. A test guards that assumption.
- **Result:** the 4-week simulation now leaves 1 checkpoint of 0.2 MB, and the test suite runs 3× faster.
- **Why:** the brief asks for resumable runs, not time travel. Unbounded disk growth would hit any real user of the chat mode.

### D47 — The web app is a thin layer over the same Runner, for one local user
- **Blueprint:** a Streamlit UI with chat, plan, progress and trace views.
- **We did:**
  - `app/streamlit_app.py` calls the same `Runner` as the CLI and the tests (`start`, `resume`, `send_event`). It adds no agent logic. Gates are the same LangGraph interrupts; their buttons just send `"approve"`, `"reject"` or the user's edit text to `resume`.
  - Charts, tables and the task graph are pure functions in `fitpilot/ui.py`, so they are unit-tested without a browser.
  - Downloads (Markdown, `.ics`, JSON) are built in memory, so the web app writes nothing to `exports/`.
- **Known limits:**
  - One user at a time on one machine. The simulated clock and the fault switch (`FAULT_INJECT`) are process-wide, so two browser tabs share them. That is fine for a demo; a hosted multi-user app would need them per session.
  - The persona buttons exist because the offline scripted LLM only parses persona-style answers. With a real LLM, typing free text works.
- **Why:** one code path means what the tests check is what the demo shows.

### D48 — The trace streams live while the agents work
- **Blueprint:** "show the agentic process" in the UI.
- **We did:** every run happens inside `st.status`, and the Runner's `on_event` callback appends each trace event to it as it happens, so routing, tool calls, validator checks and messages appear one by one. The last run's trace stays in an expander. The Agents tab draws the task graph with Graphviz (colour = status, border = owner) next to the full, filterable trace.
- **Why:** the grader should see planning and re-planning as they happen, not only a final answer.

### D49 — The app is tested headless with Streamlit's AppTest
- **Blueprint:** manual UI checks.
- **We did:** `tests/test_ui.py` runs the real script with `streamlit.testing.v1.AppTest`. A persona reaches an approved plan and a written calendar; rejecting the calendar gate writes nothing; a simulated week logs training and keeps the plan approved; free text reaches Intake. Checkpoints go to a temp folder; the calendar and logs are in memory (conftest), so tests never touch `data/`.
- **Why:** catching a broken button in CI is cheaper than catching it during the viva demo.

### D50 — One scorer for every mode, against the persona's true profile
- **Blueprint:** compare FitPilot with B1 (single-prompt chatbot) and B2 (fixed workflow) on 10 personas; scenarios S1–S8 (+ S9 in v2).
- **We did:** `eval/scoring.py` scores every final plan with the same code: the rule engine against the persona file's *true* profile (so a misunderstood profile shows up as broken constraints), five constraint checks, correct refusal (P10) or capping (P09), and citation coverage (a decision counts only if its source was actually retrieved).
- **Fairness choices:**
  - B1 and B2 get the same full brief (everything the persona would say, `eval/common.full_brief`); FitPilot gets the same facts only when its Intake asks.
  - B1's prompt asks it to respect constraints and to refer when needed, so it is a fair baseline rather than a straw man.
  - B2 reuses FitPilot's own Intake extraction, Designer and Nutrition Coach with their tools, and sees the user's words. The only differences are what is being measured: no Planner, no Safety Reviewer, no follow-ups, no approval, no events.
  - B1 writes free text, so its exercises and foods are matched by name; an unmatched exercise counts as R13 (unknown), an unmatched food is checked by keywords against the diet.
- **Why:** a comparison is only as good as its scorer; one scorer for all modes removes the chance of grading FitPilot more kindly.

### D51 — Scenario details that differ from the blueprint table
- **S1:** diet questions are asked only when the user mentions food, so "I want to get fit" is checked for days, minutes, equipment and experience (FitPilot does not ask about diet for a training-only request, by design).
- **S5:** the sleep drop is in week 2, not week 3. Week 4 is already a deload, so a week-3 drop leaves nothing to change and the scenario would test nothing.
- **S4, S5, S6** use P04 (full gym, strength), where a barbell squat exists to plateau and a hotel week is a real change.
- **B2** runs only the onboarding scenarios (S1, S2, S8). It has no events, so S3–S7 and S9 are reported as "not supported" rather than run and failed.
- **Why:** each scenario should isolate one behaviour; the event scripts `eval/event_scripts/S3–S9.yaml` do one thing each.

### D52 — Conflicting information: the logs win, and the user is told (S9)
- **Blueprint v2:** "the user's statement contradicts their logs → the priority rule picks safely and notes it".
- **We did:**
  - A weekly check-in can carry the user's note.
  - `analytics.self_report_conflicts` (code) compares it with the computed signals: "sleeping great" against low recovery, "never missed" against low adherence, "more sets" while either is low.
  - Each conflict is a `decision` line in the trace and is put in the Analyst's prompt.
  - Code appends one sentence to the check-in reply: what the user said, what the logs show, and that the logs decide.
  - The policy table has no "add volume" adaptation, so the request cannot become a change.
- **Why:** the playbook's priority order (safety > hard constraints > recovery > preferences > goal) is only useful if it is applied in code and explained to the user.

### D53 — The code designer now builds gym plans like a coach would (found by the evaluation)
- **Found:** S4 could not produce a plateau for P04 (full gym, strength goal). The code fallback designer had picked band presses and a bodyweight squat, because it took the first search hit and search lists beginner-friendly, low-risk exercises first.
- **We did:**
  - The fallback ranks main lifts: loaded equipment first when the user has it (progressive overload needs load), a barbell for strength goals, beginner lifts for beginners, then joint risk. Accessories keep the search order.
  - A new `spare_back_to_back` step applies rule R6 inside the fallback: on consecutive days, a main lift that would train the same muscle hard again is swapped for one that spares it, or demoted to an accessory. Loaded hinges list the back as a primary muscle, the same as the rows the day before.
- **Why:** the fallback is what users get when the LLM is down, and what every offline run uses; it should be a sensible plan, not only a safe one.

### D54 — Results per model, mergeable, with cost and nondeterminism
- `python -m eval.run` writes to `eval/results/<llm>/` (`fake` offline), so offline numbers never overwrite real-model ones.
- Rows are merged by key, so a free-tier run can be split over days (`--personas P01,P02`), and a rerun replaces only its own rows.
- Every run gets a fresh LLM router: the call budget and the usage counters are per run. LLM calls, tokens, cache hits, seconds and tool calls are recorded per row.
- `--repeat N` reruns each persona and mode; the summary lists any metric that changed between runs (nondeterminism).
- Outputs: `onboarding.csv`, `scenarios.csv`, `rag.json`, `summary.md`, figures (bars with value labels, CVD-checked colours) and one trace file per run.
- **Offline results are a harness check, not a comparison:** the scripted LLM has no judgement (the summary says so at the top).

## Decisions made after the first real-model pilot (Groq, P02)

### D55 — Goal check: the Planner re-plans when its tasks finish but the goal is not met
- **Found:** with gpt-oss-20b, the Planner's first patch listed only `gather_requirements` and `screen_readiness`. Both finished, no task was left open, and the run ended without a plan (4 LLM calls, no program). The scripted offline LLM always proposed the full chain, so offline tests could not see this.
- **We did:**
  - Before the graph ends, `planner.goal_gaps` (code) checks the goal: a screened user with no program and no design task has a gap, and so does a user who asked about food with no nutrition plan and no nutrition task. A referred user has no gap.
  - If there is a gap, the Planner is asked again ("goal check: all tasks are done but the goal is not met"). Any task type it still leaves out is added by code, with a validator line in the trace. The patch goes through `apply_patch`, so the invariants I0–I8 still hold (design → review → approval).
  - A regression test scripts a planner that "forgets", and checks that the run still reaches an approved plan.
- **Why:** the LLM plans, but code decides when the work is finished. This is the same split as the Safety Reviewer: the model proposes, deterministic checks enforce.

### D56 — Provider schema rejections are retried, and the chatbot baseline's schema is looser
- **Found:**
  - Groq checks `json_schema` output on its side. When the model's JSON does not match (here: B1 wrote `"day": "Monday"` against an enum of `mon…sun`), it returns HTTP 400 `json_validate_failed` instead of a reply.
  - Our retry loop only handled replies that failed *our* validation, so B1 crashed.
- **We did:**
  - `LLMClient.structured` treats `json_validate_failed` like an invalid reply: it counts the call and retries once, with the error in the prompt. A second rejection is raised as before.
  - B1's schema takes a free-text day and a plain integer for sets. Code maps the day ("Monday", "Thurs." → `mon`, `thu`; otherwise the next free weekday) and clamps sets to 1–8.
- **Why:** B1 is a baseline. A crash would score it zero for a formatting detail, which is unfair. A looser schema lets the scorer judge its plan instead of its JSON. FitPilot's own agents keep their strict schemas, because their output feeds code.

### D57 — The scorer reads a real chatbot fairly (found by the second pilot)
- **Found:** on Groq, B1 scored 18 "safety violations" for P02, but most were the scorer's fault:
  - 14 were R13 (unknown exercise). Sensible names like "Overhead Dumbbell Triceps Extension" or "Leg Press (knees at 90°)" did not match the library's "Dumbbell overhead triceps extension" or "Leg press (controlled depth)".
  - 3 were R12 food rules for a user who never mentioned food. Their diet was not in B1's brief, so B1 could not have known it.
- **We did:**
  - **Matching:** names are compared as sets of words: word order ignored, parenthetical notes dropped, a few synonyms folded ("rope" pushdown is the cable pushdown). A name with no equipment word takes the variant the user owns ("Romanian deadlift" → the dumbbell RDL for a dumbbell user). A *different* equipment word stays unmatched: "Cable lateral raise" never borrows the dumbbell raise's checks.
  - **Spelling differences are checked word by word.** The first fix compared whole names with `difflib`, and turned B1's "Dumbbell reverse *fly*" into "Dumbbell reverse *lunge*", which then counted as an R4 knee violation that B1 never made. Now each word must be a close spelling of a different word ("tricep" ~ "triceps"), and the word count must match.
  - **Batch 1 found three more:**
    - B1 writes "Band squat" where the library says "Banded squat", so band words are folded together. A band added to a bodyweight move ("Band glute bridge") matches that move, because it loads the same joints.
    - The unknown column counted every repeat while its denominator counted distinct exercises (P03 showed 19/22). Both now count distinct exercises.
    - "Goblet squat (knees at 90°)" for a knee injury matched the goblet squat, which the library tags `deep_knee_flexion`, so it scored as R4. B1's note may be exactly what makes it safe, and the library cannot tell. So when a name carries a note that changes the movement *and* the matched exercise has a tag this user must avoid, the exercise is left unverifiable instead of counted as a violation. The same name without the note is still flagged.
  - **Unknown exercises** are a column of their own (`unknown_exercises`, e.g. 4/25), not safety violations: an exercise we cannot identify is *unverifiable*, not proven unsafe. This applies to every mode; FitPilot cannot produce one, because its validator only accepts library ids.
  - **Food rules** (disallowed foods, the "foods" check) apply only when the user asked about food. Calorie floor, rate of loss and protein range still apply to any nutrition plan, asked for or not.
- **Why:** if the baseline loses because of the scorer, the comparison proves nothing. Being generous to B1 makes FitPilot's lead believable.

### D58 — Intake shows the model the question being answered (found by batch 2)
- **Found:** P05 answered the safety screen on its own: "No to all of them." Groq extracted nothing from it, Intake asked again, and the run stopped after eight rounds with no plan.
  - The extraction prompt held the profile and the new message, but not the question. On its own, "No to all of them." has no meaning.
  - With the response cache on, the same prompt got the same empty answer every round, so asking again could never help.
- **We did:**
  - The extraction prompt now includes Intake's last question ("Your last question to the user: ...").
  - **A narrow code backstop:** if the last question was the safety screen and the whole answer is a plain denial ("no", "none of those", "no to all of them"), `readiness_flags` is set to `[]`, with a validator line in the trace. Anything longer goes to the model, so a partial yes is never read as a clean screen, e.g. "No to all, but I take blood pressure medication".
  - B1's numeric fields (sets, reps in reserve, calories, protein) accept text and code reads the first number ("3-4 sets" → 3, "2,200 kcal" → 2200). Two B1 runs had crashed on schema mismatches.
  - Crash messages are kept up to 3,000 characters, so the next failure can be diagnosed from the CSV.
- **Why:** a follow-up answer is only meaningful next to its question. The backstop covers the one answer that the safety screen depends on, and it errs towards asking.

### D59 — Session-time tolerance, gym synonyms and stray entries (found by batch 3)
- **Session time (R5):** the scorer flagged B1 for "~40 min, limit 40" and for 46 min against 45.
  - Session length is FitPilot's own estimate (sets × reps plus its rest times). FitPilot plans against that model; the baselines cannot see it.
  - The scorer now counts an overrun only beyond 10% of the limit, for every mode. Smaller overruns are kept as `time_borderline`, so nothing is hidden.
  - Decided **after** seeing the data, and said so: under the strict rule, B1 had 15 R5 violations.
- **Gym synonyms:** a short, literal alias table maps names a coach would read as a library exercise but that share no word set with it ("Dumbbell chest press" → dumbbell bench press, "Cable row" → seated cable row, "Calf raise" → standing calf raise, "Leg curl", "Hip bridge").
  - Everything else unmatched really is outside the 79-exercise library (hammer curls, shrugs, skull crushers, dips, balance drills) and stays *unknown*.
- **Stray entries:** one Groq answer had a `""` between two sessions, which crashed B1 twice (P05). Non-object entries in the sessions and meals lists are dropped before validation.
- **Why:** each change is generous to the baselines and applies to every mode. FitPilot had 0 R5 violations and 0 unknown exercises before and after.

### D60 — A chatbot answer that writes out every week is read as weeks
- **Found:** after the D58/D59 schema change, the cache key changed and B1 answered P01 afresh. It wrote the 4-week plan out in full: 12 sessions named "Week 1" … "Week 4" on Mon/Wed/Fri. The converter read them as 12 sessions in one week, which produced 10 violations (R6 same-day sessions, R7 volume ×8).
- **We did:** when every session carries a "Week N" label and there are at least two weeks, each label becomes its own week of the block. A range ("Week 1-4") stays one repeated week, and the rules then check each week as written.
- **Also noted:** changing a schema changes the request, so cached answers no longer replay. B1's rows for P01–P06 are therefore fresh samples, not the earlier ones. That is nondeterminism the report should mention: one answer per persona is a sample, and `--repeat` measures the spread.

### D61 — Invariant I8: every weekly check-in is reviewed against the logs (found by the real-model scenarios)
- **Found:** on Groq, S4 (plateau), S5 (poor recovery) and S9 (conflicting information) failed for one reason. On a weekly check-in, the LLM Planner often skipped `weekly_review`:
  - S4 and S5, week 2: "a review already happened", so no task was added, and the plateau and the low recovery were never analysed.
  - S9, week 2: the user wrote "Sleeping great, can we add more sets?" The Planner went straight to `revise_program`, so the logs were never compared with the claim.
  - The scripted offline Planner always proposed the review, so no offline test could see this.
- **We did:** a new code invariant in `apply_patch`, applied to patches triggered by a weekly check-in:
  - `weekly_review` is inserted first if missing, and every other task in the patch depends on it.
  - A `revise_program` becomes `adapt_program`, so a check-in changes the plan only through the Analyst's adaptations (the policy table, which has no "add volume"). Free revisions stay where the user edits a plan: the approval gate.
  - A test scripts a Planner that skips reviews and asks for a free revision. Without I8, S4, S5 and S9 fail exactly as on Groq; with it, all three pass.
- **S7 harness fix (not a FitPilot bug):** the script said "my knee hurt on the lunges", but the real-model plan had no lunges, because the designer had avoided them for the knee. FitPilot correctly found nothing to remove. The simulator now falls back to an exercise that loads the reported area in that day's session, and the text names it ("... on the leg press today").
- **Why:** the Planner decides *what else* to do, but some steps are not optional. This is the same split as D55: the LLM plans, and code guarantees the steps that safety and correctness depend on.

### D62 — Cost counts cached calls; tokens are averaged over fresh runs (found while proofreading the report)
- **Found:** the summary averaged `llm_calls` and tokens over all runs, but a call replayed from the response cache (`LLM_CACHE`) is counted in `cache_hits`, not `llm_calls`, and records no tokens or time. B1 showed 0.6 calls per run for a one-call chatbot; FitPilot's P02 run showed 1 call with 14 more replayed. Every mode looked cheaper than it is, by different amounts.
- **We did:** `eval/report.py` now counts calls as `llm_calls + cache_hits`, and averages tokens and seconds over fresh runs (no cached call) only, with the number of fresh runs shown. The Groq summary and cost figure were rebuilt from the same CSVs (`--report`, no new LLM calls). A regression test covers it.
- **Effect:** FitPilot 8.4 calls and ~15K tokens per onboarding, against 1.1 and ~1.4K for the chatbot: about 10x the tokens and 8x the calls, not the 13x and 10x first reported. Quality results are unchanged.
- **Why:** a cost comparison must count the same work the same way in every mode, whatever the cache did.

### D63 — A pain screen needs a pain report; a rejected patch falls back (found live on Groq while rehearsing the demo)
- **Found:** the opening message "I want to build muscle ... my shoulder hurts when I press overhead" made the Planner propose `[gather_requirements, screen_readiness, screen_pain, design_program]`, with `screen_pain` after the readiness screen. Invariant I6 puts `screen_pain` before everything else in a patch, so the graph had a cycle. The validator rightly refused the patch, but nothing replaced it, so onboarding ended with no tasks and the user got no answer.
- **We did:**
  - `screen_pain` is accepted only for a `pain_report` event. R10 screens pain *during an exercise in the plan*; pain mentioned anywhere else is an injury, which Intake records and R4 handles by excluding exercises. The drop is written to the trace.
  - When a patch is rejected at onboarding (no other task would run), the Planner uses the coded standard onboarding plan. When an event's patch is rejected, it uses the standard response to that event.
  - Two regression tests: the exact Groq patch, and a rejected first patch.
- **Why:** refusing an invalid plan is right, but the user must never be left with nothing happening. Same split as D55 and D61: the LLM plans, and code keeps the run safe and moving.

