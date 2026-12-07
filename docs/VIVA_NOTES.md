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
