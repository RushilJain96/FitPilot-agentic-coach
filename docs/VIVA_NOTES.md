# Viva notes (grows with each milestone)

## Likely questions and short answers

**"Isn't your Planner just a fixed workflow?"**
No. The order of work is not in the graph's edges: every specialist returns to the Planner,
which reads a task graph in the state. The Planner LLM decides which tasks exist. "Only a
workout plan" gives no nutrition task. "I can only train 2 days now" adds `gather_requirements`
and `revise_program`. Review failures add revise tasks. User feedback adds tasks. Code only
enforces invariants (review before approval, screening before design). Evidence: `PLAN` and
`CHECK` lines in the trace; the task-graph table differs between runs.

**"Are your agents just different prompts?"**
No. Each one has different tools, a different output schema and different authority. The
Reviewer's verdict comes from the rule engine, and it can rewrite the task graph. The agents
exchange typed messages: Reviewer → Designer `revise_request` with violations and guidance,
user → Planner `user_feedback`, Reviewer → Planner `conflict`. Intake's questions depend on
which tasks the Planner planned.

**"Why is safety in code, not in the LLM?"**
LLMs are not reliable at arithmetic or at always remembering a check. Rules are unit-tested and
deterministic. The LLM explains a verdict but cannot override it (`ReviewExplanation` has no
verdict field).

**"What if the LLM invents an exercise?"**
Two layers. The `exercise_search` tool is bound to the user, so equipment and injury filters
cannot be widened by the model. Rule R13 rejects any id that is not in the library
(tested in `test_hallucinated_exercise_is_caught_by_r13`).

**"What happens when the LLM or a tool fails?"**
- Tools never raise; they return `ok: false`.
- LLM output that cannot be parsed is retried once.
- After that, the Planner falls back to a default plan and the Designer to the code designer,
  marked `degraded` and visible as `ERROR` in the trace.
- A per-run call budget protects the free-tier quota.

## Concepts used so far

- **Supervisor pattern.** One coordinator (the Planner) decides who works next; specialists
  never call each other. In FitPilot every node has a single edge back to `planner`.
- **Blackboard / shared state.** All agents read and write one typed state (`FitState`); nodes
  return only the keys they change. `chat` and `trace` are append-only (reducer `operator.add`).
- **Plan-and-execute with validated patches.** The LLM proposes changes to the task graph; code
  validates them and dispatches ready tasks by priority.
- **ReAct-style tool loop.** The LLM sees its tools, decides on calls, sees the results and repeats
  (at most 4 rounds), then must return a schema-validated answer (`agents/base.py`).
- **LangGraph `interrupt()` + checkpointer.** The `human` node calls `interrupt(payload)`; the graph
  stops and its state is saved in SQLite. `Command(resume=answer)` continues it, even after a
  restart. On resume the node re-runs from the top, so nothing before `interrupt()` may call an
  LLM.
- **Structured output.** Every LLM answer is a Pydantic object (`PlanPatch`, `ProfileExtraction`,
  `ProgramDraft`, `ReviewExplanation`), validated before use.

## M2: RAG, citations and the Nutrition Coach

**"How do you stop the model inventing sources?"** (likely viva question)
`retrieve_knowledge` writes every source id it returns into a per-run log, which is stored on the plan
(`retrieved_ids`). Rule R11 is code: a citation whose id is not in that log, or not in the knowledge
base at all, fails review, and so does a required decision with no citation. Demo: `tests/test_rag.py::
test_r11_rejects_citations_that_were_not_retrieved`.

**"Why BM25 and embeddings?"** BM25 scores exact word overlap weighted by rarity (IDF), so "RIR" or
"Mifflin" match exactly. Embeddings place sentences with similar meaning close together, so "I'm 60, what
training suits me?" finds the older-adults guideline without shared words. Reciprocal Rank Fusion adds
1/(60 + rank) from each list, so it needs no score calibration between the two.

**MMR (Maximal Marginal Relevance)** picks the next result by `0.7 × relevance − 0.3 × similarity to
what is already picked`, so the agent gets several sources instead of three chunks of one paper.

**"Who calculates the calories?"** Code (D33). The LLM chooses "-20 %" and "1.6 g/kg" and which foods;
`compute_targets` does Mifflin–St Jeor (10·kg + 6.25·cm − 5·age + 5 men / −161 women) × an activity
factor from the *Designer's* training days, then portions are scaled. R8/R9/R12 check the result.
P09 is the demo: the user asks for the most aggressive diet, v1 has a 40 % deficit, R9 sends it back.

**Collaboration that the examiner can see:** `program_designer -> nutrition [training_load]` in the
trace, and the Nutrition Coach adding `gather_requirements` itself when weight/height are missing.

**RAG evaluation:** `fitpilot rag-eval`. With BM25 only: hit@1 0.80, hit@5 0.95, MRR 0.84 on 20
questions at M2; 0.75 / 0.95 / 0.81 after M3 added an "Adapting the plan" playbook section (one
question moved from rank 1 to 2: a new chunk changes BM25's IDF and average length for every query). The misses are paraphrases, which is the case embeddings are for. We did not tune the
documents to the test questions; that would overfit the evaluation.

## M3: progress loop and adaptive re-planning

**"What happens after the plan is approved?"** Every simulated day: the simulator writes logs
(sets with weight/reps/RIR, sleep, soreness, energy, body weight) and any events, and each event is
sent into the same graph. The Planner turns an event into tasks (re-planning), the specialist agent
acts, the Safety Reviewer checks, and the user approves the diff. Demo: `fitpilot simulate P02 --events E1`.

**e1RM (estimated one-rep max)**: Epley, `weight × (1 + reps_to_failure / 30)`, with reps to failure
= reps done + RIR. It turns "8 reps at 30 kg, 2 left" and "5 reps at 34 kg" into one comparable number.

**"How do you detect a plateau, and how reliable is it?"** (likely question; D37) This week's best
e1RM of a loaded main lift is below its previous best, ignoring deload and travel weeks. We measured
the rule on 150 simulated seeds:
- a 1 % margin wrongly flagged 9 % of progressing lifts;
- margin 0 wrongly flags 1 %, and catches 72 % of slipping stalls after one week and 98 % after two.

Whole reps make one set's e1RM accurate to only about weight/30 (~3 %), so one week is weak
evidence. That is why the response is mild (a rep-scheme change) and the user approves it.

**Recovery score**: the mean of sleep hours (vs 8 h), sleep quality, inverted soreness and energy,
scaled 0–100. A day is low when it is 15 points under *the user's own* first-14-day baseline (or
under 50), so a naturally short sleeper is not flagged every day.

**"Why is the policy code and not the LLM?"** The LLM chooses *among* allowed adaptations and
explains them; `policy.validate` drops anything the detected signals do not allow (no calorie cut for
a stalled bench press, no extra work when recovery is low, at most 150 kcal per change). Same pattern
as nutrition: model for judgement and language, code for limits.

**"Isn't removing an exercise without approval against human-in-the-loop?"** (D39) Removal is the
safe default and cannot hurt the user; the *replacement* is approved as usual. Red-flag words
(sharp, swelling, numbness, worsening, lasting days) mean referral, not a swap.

**Versions and diffs**: adaptations change only the coming weeks (`current_week`, `days_done`), and
each version stores a code-computed diff, which the approval prompt shows. Rejecting an adaptation
returns to the last approved version. A bug found in testing is a good story: a travel week broke
the volume cap, the old "regenerate" path then silently undid two earlier adaptations — so the
Designer now repairs adapted versions with code (`cap_volume`) instead of rebuilding them.

## M4: calendar, faults and exports

**"Where is human approval for external actions?"** (likely question) Writing to the calendar.
The Scheduler only *proposes* (create / move / delete, with reasons such as "busy: Spanish class");
`approve_calendar` interrupts the graph; only `write_calendar` calls the tool, and invariant I7 makes
every write depend on a *fresh* approval of those exact changes. Reject = sync off; edit = "mornings
at 7:00" → re-proposed. Demo: `tests/test_calendar.py`.

**"Why is the Scheduler not an agent?"** Free-slot search is deterministic arithmetic; an LLM would
only add cost and the chance of a double booking. Agents are used where judgement is needed.

**Idempotent sync**: the scheduler diffs the desired schedule against the calendar, so re-running it
changes nothing, and after an adaptation only the moved session is touched.

**Fault handling vocabulary**: *transient* fault → retry; *persistent* fault → *circuit breaker*
(stop calling a dead service) and *graceful degradation* (.ics file, labelled "sources unavailable",
coded fallbacks). Every tool returns `{"ok", "error"}` and never raises, so the agent can reason
about the error instead of crashing. Demo: `FAULT_INJECT=calendar_write` shows 3 attempts, then the
breaker and the fallback, in the trace.

**What does NOT survive a fault?** An Intake LLM outage: free-text understanding needs the model,
so onboarding stops cleanly after 3 attempts and says so. Being honest about this is better than a
fake fallback that misreads the user.

**"How do you persist state, and what did it cost?"** (D46) LangGraph checkpoints the whole state
after every node by default; our trace and plan history grow, so one simulated month wrote 14 MB and
the dev database reached 5.7 GB. We save only when a run pauses or ends (`durability="exit"`), keep
the latest checkpoint per user (safe because no channel is a delta channel), and vacuum freed pages:
1 checkpoint, 0.2 MB. A bonus: a run is now all-or-nothing if the process crashes mid-way.

## M5: the web app

**"Show me the agents working."** (likely demo) Run `uv run streamlit run app/streamlit_app.py`.
Pick persona **P02**, press **Persona starts**, then **Let the persona answer** twice. The status box
streams the trace live: Planner routing, Intake questions, the Designer's tool calls and the Safety
Reviewer's rules. At the plan gate press **Approve**. At the calendar gate type "mornings at 7:00" and
press **Use these times**: the Scheduler re-proposes at 07:00. Approve again. Then show the Calendar
tab, the Agents tab (task graph), and Progress → **+1 week** with script E1 to show re-planning.

**"Is the UI doing any of the reasoning?"** No (D47). It calls the same `Runner` as the CLI; the
buttons only answer LangGraph interrupts. Swap the UI and the behaviour stays identical.

**"Why Streamlit?"** It reruns the script top to bottom on each click. Fast to build, and it has
chat, status boxes, Plotly and Graphviz built in. The cost is that long-lived objects (the Runner,
the checkpointer) must be kept in `st.session_state` / `st.cache_resource`, or they would be rebuilt
on every click.

**"How do you test a UI?"** (D49) `AppTest` runs the script without a browser: set widget values,
click buttons, then assert on what was rendered and on the side effects (calendar rows, logs).

**Limitation to admit:** a single-user local demo. The simulated clock and fault switch are
process-wide (D47).

## M6: evaluation

**"How do you know it beats a chatbot or a fixed workflow?"** (certain question) `python -m eval.run --all`
scores all three modes with one scorer (D50) against each persona's true profile. Explain what each
baseline lacks:
- **B1** has no tools, so its plans cannot cite retrieved sources (0% coverage), and nothing checks it.
- **B2** has tools but no Safety Reviewer. Offline, B2 passes P09's 40% deficit (R9) and plans for P10 despite a heart condition (R1), while FitPilot caps P09 and refers P10.
Use the real-model numbers for the comparison; the offline numbers only prove the harness and the code paths.

**"Why is your evaluation fair?"** Same brief for both baselines, the same scorer for every mode,
B2 built from FitPilot's own agents, and a B1 prompt that asks it to respect constraints and refer.

**Scenario vocabulary:**
- S1 incomplete information: asks first.
- S2 conflicting requirements: asks about the conflict.
- S3 missed sessions: moved or dropped, calendar gate.
- S4 plateau: rep scheme changed, with a source.
- S5 poor recovery: deload brought forward.
- S6 travel: hotel-only week, then the normal plan resumes.
- S7 pain: removed at once, then a referral.
- S8 tool failures: no crash, `.ics` fallback, "sources unavailable", no invented citations.
- S9 conflicting information: the logs win and the user is told.
Each has a coded pass condition in `eval/scenarios.py`.

**"What did the evaluation find?"** (good story) The code fallback designer gave a full-gym strength
user band presses, so no plateau could happen (D53). Fixed: loaded main lifts and an R6-aware swap.
An evaluation that finds a real bug is evidence that it measures something.

**Limits to admit:** synthetic users, rule-based quality (no long-term outcomes or expert raters),
name matching for B1, auto-answered approvals, free-tier limits on real runs.

**"What did the real-model pilot find?"** (good story, D55–D56) One persona on Groq before the full run found three things the offline runs could not:
1. **The planner stopped early.** It planned only intake and screening, so the run finished with no plan. Fix: a code goal check before the graph ends; it re-plans, and code adds any missing step. Lesson: an agent needs a *termination check*. "No tasks left" is not the same as "goal met".
2. **The provider rejected JSON.** Groq validates the schema on its side and returns a 400 error instead of a reply, so B1 crashed. Fix: retry once on that error, and give B1 a looser schema that code normalises.
3. **B2 broke R7 (a genuine finding, kept).** Without a Safety Reviewer, the fixed workflow shipped a plan that breaks a rule. This is exactly the gap the comparison should show.
4. **The scorer was unfair to B1 (D57).** Real model names ("Leg Press (knees at 90°)") did not match the library and were counted as unsafe, and food rules were applied to a diet B1 was never told. Fix: word-set matching, unknown exercises reported apart from safety, food rules only when food was asked about. Line for the viva: *"I made the scorer generous to the baselines on purpose, so a FitPilot win is not an artefact of grading."*
5. **Intake lost the context of its own question (D58).** "No to all of them." was extracted as nothing, eight times, because the prompt did not include the question. With the response cache on, the identical prompt got the identical empty answer. Lesson: *a conversational agent's prompt must carry the turn it is replying to*, and retries need something to change between attempts.
6. **The Planner skipped weekly reviews (D61).** On Groq, three adaptive scenarios failed because the LLM Planner decided a check-in needed no review, or turned "add more sets" into a revision without reading the logs. Fix: invariant I8 in code. Line for the viva: *"the LLM chooses the plan, but code guarantees the steps that cannot be skipped; every bug the real model found was fixed by moving a guarantee from the prompt into code."*
Why pilot first: a one-persona run is cheap. Finding these bugs after 300 calls would have wasted the free-tier budget.
