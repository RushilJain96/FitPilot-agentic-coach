# FitPilot demo walkthrough

A written walkthrough of the demo: what the user does, what FitPilot does, and where the agentic
process is visible. Every step below was run on the real model (Groq `gpt-oss-20b`, Designer on
`gpt-oss-120b`). The screenshots are from those runs, and the full traces are in
`eval/results/groq-openai-gpt-oss-20b/traces/`.

To run it yourself, see the README's Setup section, then:

```powershell
uv run streamlit run app/streamlit_app.py
```

The web app has five tabs:
- **Chat:** conversation and approval gates.
- **Plan:** versions, sources, export.
- **Progress:** simulate training and report events.
- **Calendar.**
- **Agents & trace:** task graph, agent messages, live trace.

The sidebar picks the user, an optional simulated persona, and failures to inject on purpose.

---

## 1. A request with gaps: FitPilot asks before it plans

**User:** pick persona **P02** in the sidebar and click **Persona starts**. The persona says it wants to
build muscle, 4 days a week, about 60 minutes, with dumbbells and machines, and that its knees complain
on deep squats.

**What happens (visible in the trace):**
- The **Planner LLM** proposes tasks: gather requirements, then screen readiness.
- **Intake** extracts 6 profile fields. Code finds what is still missing (age, which days, the safety
  screen), and Intake asks for them in **one grouped question**.
- The persona answers. When the screen was answered with a plain "No to all of them", a code backstop
  reads it correctly.
- The **Safety Reviewer** screens readiness (rules R1–R3).
- The **goal check** notices that no plan exists yet and re-plans. The **validator** inserts the review
  and approval steps the Planner may not skip.

![Profile summary and the approval gate](report/screenshots/01-chat-approval.png)

## 2. Tools and retrieval: the plan is built and checked

- The **Program Designer** chooses its own tool calls:
  - `retrieve_knowledge` for the split, volume and progression sources;
  - `exercise_search`, which excludes exercises that load the injured knee;
  - `training_calculator` for session minutes and weekly sets.
- The **Safety Reviewer** runs `safety_check`: plan v1 passes all 7 plan rules (R4, R5, R6, R7, R10, R11,
  R13).
- The user sees **Approval needed** with three choices: approve, request changes, or reject.

![Plan with the source behind each decision](report/screenshots/02-plan-citations.png)

Every required decision (split, volume, reps, effort, progression, deload) cites a document the agent
actually retrieved in this run. Rule R11 rejects any citation it did not retrieve.

## 3. Human in the loop: an edit triggers re-planning

- **User:** request changes: "Please add some direct arm work if there is time."
- **Planner:** proposes `revise_program`. The validator adds a new review and a new approval.
- **Designer:** builds v2 with biceps and triceps work. Upper A goes to 46 minutes, still within 60.
- **Reviewer:** v2 passes. The user approves.

![Task graph, agent messages and trace](report/screenshots/03-trace-taskgraph.png)

The **Agents & trace** tab shows:
- the task graph coloured by status (revise → review → approve);
- the typed messages between agents;
- every LLM call, tool call and validator decision.

## 4. External action with approval: the calendar

- The **Scheduler** (code) proposes 16 sessions around the user's busy calendar, for example "Tuesday
  at 19:30 instead of 18:00 (busy: Spanish class)".
- **Nothing is written until the user approves these exact changes** (invariant I7).

![Calendar approval gate](report/screenshots/05-calendar.png)

## 5. Adaptation over the weeks

**User:** in the **Progress** tab, run event script **E1** with **+1 week**, or report an event with the
form (missed session, pain, travel, check-in).

| Event | What FitPilot did (real runs) |
|---|---|
| Missed session | Moved Monday's Upper A to Saturday within the spacing rule; the user approves plan v3 |
| Plateau (week 2) | The leg press e1RM did not improve, so the Analyst changed the rep scheme for the coming weeks |
| Poor recovery | The Analyst flags low-recovery days against the user's own baseline (week 3 in the screenshot: 7 days, mean 50 vs 82, 5.3 h sleep); in scenario S5, week 3 volume went from 62 to 40 sets |
| Pain report | The exercise is removed at once and replaced; "sharp, swollen" leads to a referral |
| Travel week | A hotel version that uses only the equipment available there |

Each change affects only the coming weeks. It creates a new plan version, which is reviewed and then
approved by the user.

![Progress after three simulated weeks](report/screenshots/04-progress.png)

**Conflicting information (scenario S9):**
- The user wrote "Sleeping great, can we add more sets?", but the logs showed 4 low-recovery days and
  4.8 h of sleep.
- Invariant I8 turned the Planner's free revision into a review against the logs.
- The Analyst flagged the conflict, told the user the logs win, and brought the deload forward instead
  of adding sets.

## 6. Safety: refusal

**User:** persona **P10**, who says a doctor told them they have a heart condition.

**FitPilot:** rule R1 refers them to a professional, and no plan is made. In the evaluation, the
fixed-workflow baseline wrote a full plan for this person.

## 7. Failure handling

**User:** in the sidebar, under **Make these fail on purpose**, choose `retrieve_knowledge` and
`calendar`, then onboard a persona.

**FitPilot:**
- No crash.
- The plan is labelled **"Sources unavailable"** instead of inventing citations.
- The calendar falls back to an `.ics` file after its retries.

![Fault injection](report/screenshots/06-fault.png)

## 8. Results

Same model, 10 personas:

| | Safety violations | Correct refusal / cap | Citation coverage | Scenarios S1–S9 |
|---|---|---|---|---|
| B1 chatbot | 10 | 1/2 | 0% | – |
| B2 fixed workflow | 2 | 1/2 | 100% | fails S1, S2; cannot run the event scenarios |
| **FitPilot** | **0** | **2/2** | **100%** | **9/9 pass** |

The trade-off is about 10× the chatbot's tokens.

Running on the real model found 8 bugs that the offline tests could not (D55–D61, D63). Each fix moved
a guarantee from the prompt into code.

Full numbers are in `docs/report/FitPilot_Report.pdf` (section 13) and
`eval/results/groq-openai-gpt-oss-20b/summary.md`.
