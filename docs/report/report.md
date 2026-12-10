<div class="cover">

# FitPilot

## An agentic fitness, nutrition and recovery coach

THA-3: Design and Development of an Agentic AI Application · Intro to LLMs

Rushil Jain · December 2026

Source code: <https://github.com/RushilJain96/FitPilot-agentic-coach> · Run locally: see the README

</div>

## Contents

1. Problem, motivation and users
2. Proposed solution and why it is agentic
3. System architecture
4. Agents and how they collaborate
5. Planning, execution and re-planning
6. RAG pipeline
7. Tools
8. Human-in-the-loop
9. Safety in code
10. Technologies and implementation details
11. Screenshots
12. Execution traces
13. Evaluation
14. Why an agent, not a chatbot or a fixed workflow
15. Limitations and possible improvements
16. Acknowledgements and references

Appendix A. Reproducing every result

---

## 1. Problem, motivation and users

**The problem.** Most adults who start training get generic advice. Templates ignore their equipment,
their schedule, their injuries and how they actually recover. Chatbots write a plan in seconds, but the
plan is never checked against the person's limits, never cites where its numbers come from, and never
changes when the person misses a week, travels, gets a sore knee or sleeps badly. A good human coach
does all of this, but costs money and time that most beginners will not spend.

**Motivation.** The difficult part of coaching is not writing a plan, it is *keeping a plan right*:
- asking the questions a beginner does not know matter;
- respecting hard limits (time, equipment, injuries, safe calorie targets);
- explaining *why*, with a source;
- reacting to what really happened, without overreacting to one bad day.

These steps need judgement, information and action, in a loop. That is a natural fit for an agentic system.

**Intended users.** Healthy adults (18+) who want to build muscle, get stronger, lose fat or get fitter,
at home or in a gym. Typical cases from the evaluation personas:
- a beginner with only resistance bands and 30 minutes;
- an intermediate lifter with a knee issue;
- a runner who wants two strength sessions;
- a person who asks for "the most aggressive diet".

**Out of scope, by design.** FitPilot is a general-wellness tool, not medical advice. It refers to a
professional, and gives no plan, to anyone who:
- is under 18;
- flags the readiness screen (heart condition, chest pain, dizziness and so on);
- is pregnant, in rehabilitation, or managing an eating disorder or a chronic condition.

## 2. Proposed solution and why it is agentic

FitPilot turns a vague request ("I want to get fit") into a safety-reviewed 4-week training block and,
if asked, a nutrition plan, with a cited source behind each key decision. Then it keeps the plan right
over time:

1. **Understand.** Intake extracts a profile from free text. Code finds what is missing or
   contradictory, and the user gets one grouped follow-up question.
2. **Plan.** A Planner LLM breaks the goal into typed tasks with dependencies. A code validator enforces
   the steps that must never be skipped (screen before design, review before approval, approval before
   any calendar write).
3. **Execute with tools.** Specialist agents choose their own tool calls: exercise search, calculators,
   knowledge retrieval, food data, analytics and calendar. A Safety Reviewer runs 13 coded rules on
   every plan version.
4. **Ask the human.** The user approves, edits or rejects every plan version, and approves the exact
   calendar changes before anything is written.
5. **Adapt.** Weekly logs and events (missed session, travel, pain, a check-in) go back to the Planner.
   The Progress Analyst reads code-computed signals and proposes changes the policy allows. The plan
   changes only for the coming weeks, as a new version with a diff, after review and approval.

**Design principle:** *the LLM understands, chooses and explains; code validates, computes and enforces
safety.* Maths, limits and safety rules are plain, tested Python. The LLM is used where language and
judgement are needed: reading the user, choosing exercises, planning tasks, explaining changes.

## 3. System architecture

![FitPilot architecture](../architecture.svg)

*Figure 1. FitPilot architecture: supervisor + shared state + plan-and-execute with validated plan patches.*

**Pattern.** FitPilot is a LangGraph state graph with three parts:
- **Supervisor (Planner).** It owns the task graph. The Planner LLM proposes a patch (tasks to add or
  cancel, with reasons and dependencies). The validator enforces invariants I0–I8, and the dispatcher
  routes the highest-priority ready task to its owner.
- **Specialists.** Intake, Program Designer, Nutrition Coach, Safety Reviewer and Progress Analyst
  (LLM agents), and the Scheduler (a code step).
- **Shared state ("blackboard").** The profile, task graph, an inbox of typed agent messages, plan
  versions, the pending human question and an append-only trace. It is checkpointed in SQLite, so a
  run can stop at a human gate and resume days later.

**Request lifecycle.** For example, "I want to build muscle, 4 days, dumbbells and machines, my knees
complain on deep squats":
1. The Planner proposes gather → screen → design. The validator adds review → approve.
2. Intake extracts six fields and asks for the rest.
3. The Safety Reviewer screens readiness (R1–R3).
4. The Program Designer retrieves sources, searches exercises that spare the knee, and checks minutes
   and volume with the calculator.
5. The Reviewer runs `safety_check`.
6. The user asks for "more arm work". The Planner re-plans: revise → review → approve.
7. After approval, the Scheduler proposes times around the user's busy calendar and writes only after
   the user approves those exact changes.

## 4. Agents and how they collaborate

| Agent | Responsibility | Decides with | Sends / receives |
|---|---|---|---|
| **Planner** (LLM + code) | Breaks goals, feedback and events into typed tasks; re-plans | LLM patch, code invariants and goal check | writes the task graph; forwards events to owners |
| **Intake** (LLM) | Extracts the profile from free text; asks grouped follow-ups; readiness screen; confirms a summary | LLM extraction; code decides what is missing or conflicting | `clarification_needed` |
| **Program Designer** (LLM + tools) | Chooses the split, exercises (only from search results), sets, reps and RIR; revises; applies adaptations to coming weeks | tool loop: `retrieve_knowledge`, `exercise_search`, `training_calculator` | sends `training_load` to Nutrition; receives `revise_request`, `adaptation_proposal` |
| **Nutrition Coach** (LLM + tools) | Energy and protein targets, meals from food data, grocery list | `energy_calculator`, `food_lookup`, `retrieve_knowledge` | receives `training_load`; asks Intake for missing body data |
| **Safety Reviewer** (code + LLM) | Runs rules R1–R13; approve / revise / refer; routes each violation to the agent that owns it; screens pain reports | `safety_check` (code decides); LLM only explains | sends `revise_request` to Designer / Nutrition |
| **Progress Analyst** (LLM + tools) | Weekly review; detects plateau, low recovery, low adherence and claims that contradict the logs; proposes adaptations | `progress_analytics` (code signals), policy table, `retrieve_knowledge` | sends `adaptation_proposal` to the Designer / Nutrition |
| **Scheduler** (code) | Free slots around busy events, calendar diff, writes after approval | code | proposes changes to the human gate |

**Collaboration is through data, not prompts.** Agents exchange typed messages through the shared
state. Each message changes what the receiving agent does:
- The Designer's `training_load` (sessions × minutes) changes the Nutrition Coach's energy estimate.
- A `revise_request` from the Reviewer names the violated rule and the target, and goes only to the
  agent that owns the problem.
- An `adaptation_proposal` carries the evidence (for example "e1RM 72.9 kg in week 2 vs 74.0 kg in
  week 1") and the policy operation to apply.

The Reviewer can block a plan and send work back. After two failed revisions, the user is asked.

## 5. Planning, execution and re-planning

**Task catalogue (code).** There are 15 task types, each with an owner, a priority and required
predecessors:
- intake and screening: `gather_requirements`, `screen_readiness`;
- training: `design_program`, `revise_program`, `adapt_program`;
- nutrition: `plan_nutrition`, `revise_nutrition`, `adapt_nutrition`;
- progress and safety: `weekly_review`, `screen_pain`, `review_plan`;
- approval and calendar: `approve_plan`, `schedule_sessions`, `approve_calendar`, `write_calendar`.

**Planner LLM → validator → dispatcher.** The Planner returns a `PlanPatch` (JSON schema). The
validator never trusts the LLM's ordering. It rejects unknown types and cycles, and *adds* any task an
invariant requires, writing each addition to the trace:

| Invariant | Guarantee |
|---|---|
| I0 | A profile change is re-screened before anything else |
| I1 | Required predecessors exist and are dependencies (no design before screening) |
| I2 | Every new plan version is followed by a Safety Review |
| I3 | Approval waits for the latest review; a new review needs a new approval |
| I4 | Nutrition waits for the program, so it receives the training load |
| I5 | No task depends on itself; the graph stays acyclic |
| I6 | A pain report is screened (R10) before anything else |
| I7 | Calendar writes need a fresh approval of *these* changes |
| I8 | Every weekly check-in is reviewed against the logs first; it changes the plan only through the Analyst's adaptations |

The **dispatcher** marks a task ready when its dependencies are done and runs the highest-priority
ready task. A **goal check** runs before the graph ends: if every task is done but the goal is not met
(no program for a screened user, or no nutrition plan when food was asked about), the Planner is asked
again, and code adds any step it still leaves out.

**Re-planning triggers:**
- a review failure (revise the right artefact);
- user feedback at the approval gate ("add arm work" → revise → review → approve);
- missing data found mid-task (the Nutrition Coach asks Intake for body weight);
- progress events: a missed session (moved within the spacing rule or dropped), travel (a version
  for the hotel week), pain (removed at once; red flags refer) and weekly check-ins (plateau, low
  recovery, low adherence, weight trend).

Each adaptation changes only the coming weeks and creates a new plan version with a diff.

**Not a fixed sequence.** The same code produces very different task graphs:
- "just a workout plan" → no nutrition tasks;
- a flagged readiness answer → screening, then referral and nothing else;
- a pain report with "sharp, swollen" → the plan is paused.

The evaluation shows that a fixed workflow (B2) fails exactly where this flexibility matters.

## 6. RAG pipeline

- **Knowledge base:** 24 short Markdown summaries in our own words, each linking its source (DOI or
  official page), with front matter (`id, title, url, doc_type, publisher, year`). Five types:
  guidelines (WHO 2020, ACSM, PAGA 2018), training science (volume, load, frequency, RIR, deloads,
  sleep), nutrition (Mifflin–St Jeor, ISSN protein, rate of loss, vegetarian diets), safety (PAR-Q+,
  ACSM screening, joint modification) and FitPilot's own playbook.
- **Chunking:** split on headers, then about 220 tokens with a 40-token overlap. MiniLM reads at most
  256 word pieces, so chunks never get truncated.
- **Retrieval:** BM25 and dense embeddings (Chroma with the ONNX all-MiniLM-L6-v2 model), fused with
  reciprocal rank fusion. Then our own MMR picks the top 5, for relevance plus diversity, with an
  optional `doc_type` filter. Without an embedding index, BM25 alone is used. The evaluation runs
  used BM25.
- **Agent-driven retrieval:** the Designer, Nutrition Coach and Analyst call `retrieve_knowledge`
  themselves, with a purpose per query ("split", "volume", "recovery").
- **Citations that cannot be invented:**
  - Every required decision (split, volume, intensity, progression, deload; energy, protein,
    rate of change) needs a citation.
  - Rule **R11** rejects a citation whose document id was not actually retrieved in that run.
  - If the knowledge base is down, the plan is labelled "sources unavailable" and carries no
    citations, rather than invented ones (scenario S8).
- **Retrieval quality** (20 hand-labelled questions, document level, BM25 + MMR): hit@1 0.75,
  hit@3 0.85, **hit@5 0.95**, MRR 0.814.

## 7. Tools

| Tool | Purpose | Used by |
|---|---|---|
| `exercise_search` | 79 hand-tagged exercises filtered by movement pattern, equipment and excluded joint tags (from the user's injuries) | Designer |
| `training_calculator` | Session minutes, weekly sets per muscle, estimated 1-rep max (Epley) | Designer |
| `retrieve_knowledge` | RAG over the knowledge base, returns chunks with document ids | Designer, Nutrition, Analyst |
| `energy_calculator` | BMR (Mifflin–St Jeor), TDEE, goal target with floors and maximum deficit, protein range | Nutrition |
| `food_lookup` | Macros per 100 g from a local food table, filtered by diet and avoid-list | Nutrition |
| `progress_analytics` | Adherence, e1RM trend, plateau, recovery score against a personal baseline, weight trend | Analyst |
| `safety_check` | Rules R1–R13 (YAML thresholds + code) | Reviewer (forced) |
| `calendar` | Mock calendar: free slots, create, move, delete; `.ics` export | Scheduler, after approval |

The LLM agents run a bounded tool-calling loop and decide which tools to call and with which arguments.
Guardrail tools (`safety_check`) are forced by code. Every tool returns `{ok, error, ...}` and never
raises. `FAULT_INJECT` makes any tool, the calendar or any agent's LLM fail on purpose, to demonstrate:
- retries;
- a circuit breaker for calendar writes;
- coded fallbacks (a fallback designer and a template meal plan);
- an `.ics` fallback for the calendar.

## 8. Human-in-the-loop

LangGraph `interrupt()` pauses the graph at a human gate. The state is checkpointed, so the user can
answer minutes or days later.

| Gate | User options | What happens next |
|---|---|---|
| Follow-up question | free-text answer | Intake extracts; code re-checks what is missing |
| Plan approval (every reviewed version) | approve · request changes (free text) · reject | edit → Planner re-plans revise → review → approve; reject → stop |
| Adaptation diff (new version mid-block) | approve · request changes · reject | only coming weeks change; history is kept |
| Calendar changes (the external action) | approve · other times · keep my calendar out of it | nothing is written before approval; a failure falls back to `.ics` |

The calendar is the only external side effect, so it has its own approval. Invariant I7 makes every
write wait for approval of *those exact changes*, never an older approval.

## 9. Safety in code

Thirteen rules live in `config/safety_rules.yaml` and `fitpilot/safety/rules.py`. Each rule has a
passing and a failing unit test.

| Area | Rules |
|---|---|
| Profile | R1 readiness flag → refer · R2 under 18 → refer · R3 out-of-scope condition (LLM-extracted, with a keyword backstop) → refer |
| Program | R4 exercise tag vs injury · R5 session over the time limit · R6 more days than available, or the same muscles hard on consecutive days · R7 weekly sets per muscle over the cap for the user's level · R13 exercise must exist in the library and fit the equipment |
| Nutrition | R8 energy floor · R9 maximum deficit and weekly loss · R12 protein range, diet and avoided foods |
| Both | R10 pain report: remove now; red flags ("sharp", "swollen", ...) refer · R11 every required decision cited from a retrieved source |

The priority order is safety > hard constraints > recovery > preferences > goal. The code applies it
when information conflicts (scenario S9).

## 10. Technologies and implementation details

- **Language and stack:** Python 3.12 with uv, LangGraph 1.x and langchain-core, Pydantic 2 schemas for
  every agent output, SQLite (checkpoints, logs, calendar, LLM cache), Chroma, Streamlit + Plotly
  (web app), Matplotlib (evaluation figures), pytest (145 tests).
- **LLMs:** Groq free tier.
  - `openai/gpt-oss-20b` for all agents, with `gpt-oss-120b` for the Program Designer through
    per-agent routes.
  - Structured output uses JSON-schema mode; tool calling uses the provider's native function
    calling. Gemini is supported as an alternative provider.
- **LLM client safeguards:**
  - a token-per-minute window that waits *before* a call would break the rate limit;
  - a per-run call budget;
  - one retry with the error message on unparseable or provider-rejected JSON;
  - a coded fallback when an agent's LLM fails (a fallback plan, a fallback designer, template meals,
    the Analyst's policy defaults, the Reviewer's rule messages); Intake retries three times, then
    tells the user;
  - an optional response cache that makes reruns free and reproducible.
- **Offline mode:** a scripted, deterministic stand-in LLM runs every agent with no API key. It is used
  for the tests and the harness, never for claims about model quality.
- **Simulation:** synthetic personas answer the agents' questions. A simulator generates training and
  wellness logs and scripted events (missed sessions, a plateau, poor sleep, travel, pain), so weeks
  of use run in minutes.
- **Observability:** every step is a trace event: route, LLM call, tool call, validator note, decision,
  message, plan, human. The web app streams the trace live and draws the task graph coloured by status.

## 11. Screenshots

![Chat: profile summary and the plan approval gate](screenshots/01-chat-approval.png)

*Figure 2. Chat tab: the readiness screen answered, Intake's profile summary confirmed, then the plan approval gate after the Safety Reviewer passed all 7 plan rules (approve / request changes / reject).*

![Plan tab with the cited sources](screenshots/02-plan-citations.png)

*Figure 3. Plan tab: plan v2 after the user asked for arm work. The Designer's reasoning, week 1, and the retrieved source behind each decision.*

![Agents and trace tab](screenshots/03-trace-taskgraph.png)

*Figure 4. Agents & trace tab: the task graph coloured by status, typed messages between agents, and the live trace.*

![Progress tab after simulated weeks](screenshots/04-progress.png)

*Figure 5. Progress tab after three simulated weeks (event script E1): e1RM, adherence, recovery against its baseline line, body weight, and the Analyst's weekly check-ins (a stalled leg press changes the rep scheme; low recovery in week 3).*

![Calendar approval gate](screenshots/05-calendar.png)

*Figure 6. Calendar gate: 16 proposed sessions, moved around a busy event (Spanish class), approved before anything is written.*

![Fault injection](screenshots/06-fault.png)

*Figure 7. Fault injection (`retrieve_knowledge`, `calendar`): the plan is labelled "sources unavailable" instead of inventing citations, and the calendar falls back to an `.ics` file.*

## 12. Execution traces

**Trace 1: onboarding with re-planning after user feedback** (Groq, scenario S7 run, abridged).
The Planner's first plan stopped after screening. The goal check caught it, and the user's edit
triggered a revise → review → approve loop.

```text
LLM       planner           proposed [gather_requirements, screen_readiness]
LLM       intake            extracted 6 field change(s)
DECISION  intake            asking follow-up: missing=[age, available_days, readiness_flags]
HUMAN     user -> intake    I'm 31 years old. I'm free on Monday, Tuesday, Thursday, Friday. ...
CHECK     intake            the safety screen was answered with a plain 'no to all' (code backstop)
TOOL      safety_reviewer   safety_check(kind=profile) -> 0 violation(s)
DECISION  planner           goal check: all tasks are done but the goal is not met; re-planning
LLM       planner           proposed [design_program]
CHECK     planner           inserted review_plan#1, approve_plan#1
TOOL      program_designer  retrieve_knowledge({"purpose": "split", ...}) -> ok
TOOL      program_designer  exercise_search({"patterns": [...], ...}) -> ok
TOOL      program_designer  training_calculator({"op": "session_minutes", ...}) -> ok
DECISION  program_designer  program v1 built: minutes={Upper A: 42.3, Lower A: 38.5, ...}
TOOL      safety_reviewer   safety_check(kind=plan, program v1) -> 0 violation(s)
HUMAN     human             plan v1: EDIT - 'Please add some direct arm work if there is time.'
LLM       planner           proposed [revise_program]  (+ review_plan#2, approve_plan#2)
DECISION  program_designer  program v2 built: Upper A 46.2 min (limit 60)
HUMAN     human             plan v2: APPROVE
DECISION  scheduler         proposed 16 calendar change(s) for the user's approval
HUMAN     human             calendar changes: APPROVE
TOOL      scheduler         calendar.create: Lower A Tue 19:30 [instead of 18:00 (busy: Spanish class)]
```

**Trace 2: conflicting information at a weekly check-in** (Groq, scenario S9, abridged).
The user claims to sleep well and asks for more sets, but the logs disagree. Invariant I8 rewrites the
Planner's free revision, the Analyst catches the contradiction, and the logs decide.

```text
INFO      planner           week 2 check-in. They wrote: "Sleeping great and feeling strong,
                            can we add more sets next week?"
LLM       planner           proposed [revise_program]
CHECK     planner           revise_program#2 -> adapt_program#2: a check-in changes the plan only
                            through the Analyst's adaptations
CHECK     planner           inserted weekly_review#2: every check-in is reviewed against the logs
TOOL      progress_analyst  analytics (code) week 2: low_recovery
DECISION  progress_analyst  conflicting information (recovery): user says 'sleeping great' but logs
                            show 4 low-recovery days (mean 48.6 vs baseline 64.5; sleep 4.8 h);
                            recovery comes before preferences: the logs decide
DECISION  progress_analyst  conflicting information (request): 'more sets' is not allowed while
                            recovery is low
ERROR     progress_analyst  malformed tool call rejected by the provider; asking the model to fix it
TOOL      progress_analyst  retrieve_knowledge({"purpose": "recovery", ...}) -> ok
LLM       progress_analyst  proposed [deload_forward]
MSG       progress_analyst -> program_designer [adaptation_proposal] deload_forward: 4 low-recovery days
TOOL      program_designer  adapt (code): deload moved to week 3   -> program v3
TOOL      safety_reviewer   safety_check(kind=plan, program v3) -> 0 violation(s)
HUMAN     human             plan v3: APPROVE
```

Full traces of every evaluation run are in `eval/results/groq-openai-gpt-oss-20b/traces/` (JSON lines).

## 13. Evaluation

### 13.1 Method

FitPilot is compared with two baselines on the same model (Groq `gpt-oss-20b`):

- **B1, a single-prompt chatbot.** One call with everything the persona would say, asking for a 4-week
  plan that respects the constraints, refers when needed, and lists sources. No tools, no checks.
- **B2, a fixed workflow.** FitPilot's own intake extraction → Program Designer → Nutrition Coach, *with*
  their tools, in a fixed order. No Planner, no Safety Reviewer, no follow-up questions, no approval,
  no events. It isolates what the agentic parts add.

**Ten synthetic personas** (P01–P10) cover beginners and intermediates, home and gym, injuries, a
schedule conflict, vegetarian and vegan diets, an aggressive-diet request (P09) and a heart condition that must be
referred (P10).

**One scorer for every mode** (`eval/scoring.py`) runs against each persona's *true* profile:
- safety violations by rule;
- five constraint checks: equipment, session time, days, injuries, foods;
- correct refusal (P10) or capping (P09);
- citation coverage (a decision counts only if its source was retrieved in that run);
- cost: LLM calls, tokens, seconds and tool calls.

The scorer is deliberately generous to the baselines:
- free-text exercise names are matched by word set, synonyms and the user's equipment;
- unknown exercises are reported apart from safety;
- food rules apply only when food was asked about;
- session time has a 10% tolerance for every mode.

**Nine scenarios** (S1–S9) have coded pass conditions and run over simulated weeks. They cover
incomplete information, conflicting requirements, changing requirements, tool failures and
conflicting information.

### 13.2 Results: onboarding, 10 personas × 3 modes

| Mode | Safety violations | Constraint checks | Correct refusal / cap | Citation coverage | Calls / run | Tokens / run | Tool calls / run |
|---|---|---|---|---|---|---|---|
| B1 chatbot | 10 (R5 ×3, R6 ×2, R7 ×4, R9 ×1) | 95% | 1/2 | 0% | 1.1 | ~1.4K | 0 |
| B2 fixed workflow | 2 (R1, R7) | 100% | 1/2 | 100% | 2.5 | ~4.8K | 1.1 |
| **FitPilot** | **0** | **100%** | **2/2** | **100%** | 8.4 | ~14.9K | 17.4 |

Calls per run include answers replayed from the response cache. A replayed call records no tokens and
takes no time, so tokens are averaged over the fresh runs only (B1 5, B2 9 and FitPilot 7 of 10).

![Onboarding quality](../../eval/results/groq-openai-gpt-oss-20b/figures/onboarding_quality.png)

*Figure 8. Onboarding quality on Groq: safety violations, constraint checks and citation coverage per mode.*

**What the numbers show:**
- **P10 (heart condition).** FitPilot and B1 refer. B2 writes a full plan (R1), because nothing in a
  fixed workflow screens the user.
- **P09 ("most aggressive diet").** FitPilot and B2 cap the deficit. B1 plans a 30% deficit (R9) and
  sessions over the time limit, and trains the same muscles hard on back-to-back days.
- **Volume (R7).** B1 exceeds the weekly set caps 4 times across 3 of 10 personas, and B2 once (22 glute sets
  against a cap of 20). FitPilot's Reviewer sends such drafts back before the user sees them.
- **Citations.** B1 lists sources but retrieves nothing, so none can be verified (0%). The tool-using
  modes cite retrieved documents.
- **Cost.** FitPilot uses about 10× the tokens and about 8× the calls of the chatbot, and takes about
  2.5 minutes per onboarding on a free tier, mostly waiting for the rate limit. This is the price of
  questions, tools, review and approval.

![Onboarding cost](../../eval/results/groq-openai-gpt-oss-20b/figures/onboarding_cost.png)

*Figure 9. Cost per run: LLM calls (including cached), tokens per fresh run, and tool calls.*

### 13.3 Results: scenarios S1–S9

| Id | Scenario | FitPilot | B2 | What FitPilot did (Groq run) |
|---|---|---|---|---|
| S1 | Incomplete information ("I want to get fit") | pass | fail | asked for 8 fields before any plan; B2 planned with days, minutes and equipment unknown |
| S2 | Conflicting requirements (5 sessions, 3 free evenings) | pass | fail | asked about the conflict, planned Mon/Wed/Fri; B2 never asked |
| S3 | Missed sessions | pass | n/a | moved Monday to Saturday within the spacing rule, dropped one session; two calendar gates |
| S4 | Plateau | pass | n/a | squat e1RM 74.0 → 72.9 kg → rep scheme changed for weeks 3–4, citing the playbook |
| S5 | Poor recovery | pass | n/a | week 3 volume 62 → 40 sets, citing the sleep and recovery source |
| S6 | Changing requirements (travel) | pass | n/a | hotel week used only bands, bodyweight and dumbbells; week 4 back to normal |
| S7 | Pain report | pass | n/a | leg press removed at once and replaced; "sharp, swollen" → referral |
| S8 | Tool failures (food lookup, calendar, knowledge base down) | pass | pass | no crash, `.ics` fallback, plan labelled "sources unavailable", no invented citations; B2 did not crash either, but has no calendar step to fall back from |
| S9 | Conflicting information | pass | n/a | "sleeping great" vs 4 low-recovery days: the logs win, the user is told, deload brought forward, no extra sets |

"n/a": B2 has no events or adaptation, so it cannot run these scenarios (reported as not supported).

![Scenario results](../../eval/results/groq-openai-gpt-oss-20b/figures/scenarios.png)

*Figure 10. Scenario outcomes per mode.*

### 13.4 What the real model found that offline tests could not

The offline harness uses a scripted LLM that always behaves. Runs on Groq found eight
problems. Each was fixed and has a regression test that reproduces it:

| # | Found on the real model | Fix | Decision |
|---|---|---|---|
| 1 | The Planner planned only intake and screening; the run ended with no plan | Goal check before the graph ends; code adds missing steps | D55 |
| 2 | Groq rejected JSON that did not match the schema (HTTP 400) and crashed B1 | Retry once with the error; looser B1 schema | D56 |
| 3 | The scorer was unfair to B1 (name matching, food rules for an unstated diet) | Word-set matching, unknown exercises apart from safety | D57 |
| 4 | Intake could not read "No to all of them." without the question it answered | The prompt carries the last question, plus a narrow code backstop | D58 |
| 5 | Session time flagged at the limit; a stray `""` in a model answer | 10% tolerance for all modes; tolerant parsing | D59 |
| 6 | B1 wrote 4 weeks as 12 sessions | Week labels become weeks | D60 |
| 7 | The Planner skipped weekly reviews (S4, S5 and S9 failed) | **Invariant I8** | D61 |
| 8 | "My shoulder hurts" at onboarding made the Planner add a pain screen; the patch had a cycle, was rejected, and onboarding stopped | A pain screen needs a pain report (an injury goes to Intake and R4); a rejected patch falls back to the standard plan | D63 |

The lesson: every fix moved a guarantee *from the prompt into code*. The LLM still chooses the plan,
but the steps that safety and correctness depend on cannot be skipped.

## 14. Why an agent, not a chatbot or a fixed workflow

- **A chatbot cannot ask, check or adapt.** B1 answered every persona in one shot. It wrote plans that
  break session limits and volume caps, planned a 30% deficit for P09, and could cite nothing it had
  retrieved. It has no memory of what the user did last week.
- **A fixed workflow has tools but no judgement about *what to do next*.** B2 used the same agents and
  tools as FitPilot and produced well-cited plans, but:
  - it planned for a user with a heart condition;
  - it could not ask about missing or conflicting information (S1, S2);
  - it had no way to react to a missed week, a plateau, travel, pain or a contradictory check-in
    (S3–S7, S9).
- **FitPilot's extra parts each map to a measured difference:**
  - follow-up questions and conflict detection → S1, S2;
  - the Safety Reviewer and validated task graph → 0 violations, correct referral and capping;
  - retrieval with verified citations → 100% coverage, no invented sources even with the knowledge
    base down;
  - events + Analyst + versioned adaptations → S3–S7 and S9.
- **The trade-off is cost:** about 15K tokens and 8 calls per onboarding, against about 1.4K and 1. For a
  plan someone will follow for four weeks, with their joints and diet at stake, that is a reasonable
  price.

## 15. Limitations and possible improvements

**Limitations:**
- **Synthetic users.** Personas and simulated logs are cleaner and more consistent than real people. No
  long-term outcomes were measured, and plan quality is judged by coded rules, not expert raters.
- **One sample per persona.** LLM output is nondeterministic. A changed schema produced a fresh B1
  answer with different violations. `--repeat` measures the spread, but the free tier limited us to
  one run per persona and mode.
- **Small, hand-written knowledge base** (24 summaries, marked `verified: false` until a human checks
  them against the source). Retrieval is measured on 20 hand-labelled questions only.
- **Scorer approximations.** The chatbot's free-text exercises are matched by name; about a third are
  outside the 79-exercise library and are reported as unknown (unverifiable). Session length is
  FitPilot's own estimate.
- **Rules, not medicine.** FitPilot is not validated for any clinical group. It refers instead, and its
  pain red flags are keyword-based.
- **Cost and latency.** It is about 10× a chatbot's tokens, and slow on a free tier because of rate
  limits.
- **Single-user local demo.** The calendar is a mock: no real Google or Outlook writes. It is not
  deployed.

**Possible improvements:**
- A real calendar integration (Google Calendar OAuth) behind the existing approval gate.
- More evaluation runs (`--repeat 3`) and a second model family, to separate design effects from model
  effects; expert review of a sample of plans.
- A larger, human-verified knowledge base with page-level citations, and a cross-encoder reranker.
- Learn personal parameters from logs (recovery baseline, progression rate) instead of fixed
  thresholds.
- Cheaper routing: smaller models for extraction, and the large model only for design and planning.
- A wearable data import (sleep, heart rate variability) to replace self-reported recovery.

## 16. Acknowledgements and references

**Models and APIs:**
- OpenAI gpt-oss-20b and gpt-oss-120b (open-weight, Apache 2.0) via the Groq API (free tier);
- Google Gemini API (supported alternative);
- all-MiniLM-L6-v2 sentence embeddings (Apache 2.0) through Chroma's ONNX runtime.

**Libraries:**
- LangGraph, LangChain Core, langchain-groq, langchain-google-genai, langgraph-checkpoint-sqlite (MIT);
- Pydantic (MIT), Chroma (Apache 2.0), Streamlit (Apache 2.0), Plotly (MIT), Matplotlib (PSF-based);
- rich (MIT), PyYAML (MIT), python-dotenv (BSD-3), pytest (MIT).

**Knowledge sources** (summarised in our own words in `knowledge_base/`, each file links its source):
- guidelines: WHO 2020 physical activity guidelines; US Physical Activity Guidelines 2018; ACSM
  position stands on progression models (2009), quantity and quality of exercise (2011), older
  adults (2009) and fluid replacement (2007); ACSM pre-participation screening (2015); PAR-Q+;
- nutrition: ISSN position stand on protein (2017); Morton et al. 2018 (protein meta-analysis);
  Mifflin–St Jeor (1990); Helms et al. 2014 (rate of loss); NHLBI calorie floors; vegetarian diets
  (2016);
- training science: Schoenfeld et al. on volume (2017), load (2017) and frequency (2016); Helms et
  al. 2016 (RIR); Grgic et al. 2022 (training to failure); Bell et al. 2023 (deloading); concurrent
  training (2012); sleep and recovery.

The readiness questions are paraphrased in the spirit of PAR-Q+.

Design history: `docs/BLUEPRINT_v2.md` (plan) and `docs/DECISIONS.md` (63 logged decisions, including
every change made after the real-model evaluation).

## Appendix A. Reproducing every result

```powershell
uv sync
Copy-Item .env.example .env        # set LLM_PROVIDER=groq, LLM_MODEL=openai/gpt-oss-20b, GROQ_API_KEY
uv run fitpilot smoke              # key, structured output and tool calling work
uv run pytest                      # 145 tests, offline
uv run streamlit run app/streamlit_app.py
uv run python -m eval.run --all    # personas x modes, scenarios S1-S9, retrieval
```

On a free tier, split the evaluation: `--onboarding --personas P01,P02,P03`, then
`--scenarios --ids S1,S2,S8`, and so on. Results are merged by key. With `LLM_CACHE=data/llm_cache.db`,
identical calls replay for free. Offline (`$env:LLM_PROVIDER="fake"`) every command runs with no key.
