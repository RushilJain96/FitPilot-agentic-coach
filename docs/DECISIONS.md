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
