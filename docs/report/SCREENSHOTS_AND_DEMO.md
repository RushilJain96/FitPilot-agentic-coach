# Screenshots for the report, and the demo script

## Before you start

```powershell
uv run streamlit run app/streamlit_app.py
```

- Use the real model (`LLM_PROVIDER=groq` in `.env`), so the screens show real agent output.
- Use a wide browser window (about 1400 px) so the tables are not squeezed.
- Save each screenshot as a PNG in `docs/report/screenshots/`, with the exact file name below.
- Then rebuild the report. Each placeholder box is replaced automatically:

```powershell
uv run python docs/report/build.py
```

## The six screenshots

| File | How to get it | What must be visible |
|---|---|---|
| `01-chat-approval.png` | Sidebar: pick persona **P02**, click **Persona starts**, then **Let the persona answer / decide** until the plan approval gate appears | Intake's grouped follow-up question, the persona's answer, and the approve / request changes / reject buttons |
| `02-plan-citations.png` | **Plan** tab after P02 has edited and approved (version 2) | the weekly table, the cited sources list, and the diff from v1 ("added dumbbell curl ...") |
| `03-trace-taskgraph.png` | **Agents & trace** tab | the task graph coloured by status, a few `MSG` lines between agents, and `CHECK` (validator) lines in the trace |
| `04-progress.png` | **Progress** tab: simulate weeks with event script **E1** | the e1RM and recovery charts and an adaptation (e.g. a deload or rep-scheme change) |
| `05-calendar.png` | **Chat** tab at the calendar gate, or the **Calendar** tab after approving | proposed times around busy events (grey), FitPilot sessions (green) |
| `06-fault.png` | Sidebar: in **Make these fail on purpose**, pick `retrieve_knowledge` and `calendar`, then onboard a persona | the "sources unavailable" label on the plan and the `.ics` fallback message |

**Tip.** If a screen is long, capture only the part that the caption describes. In the PDF, about
900 × 550 px reads best.

## Demo script (about 6–7 minutes)

The brief asks that "the underlying agentic process should be visible, not just the final output",
so keep the **Agents & trace** tab, or the live trace in the chat, visible while things happen.

1. **Problem, 20 s.** "FitPilot keeps a training plan right over time: it asks, checks, cites,
   asks for approval and adapts."
2. **Incomplete info and follow-ups, 1 min.**
   - Type "I want to get fit".
   - Show the grouped question and the readiness screen.
   - Point at the trace: the Planner's task graph, and the validator's inserted review and approval.
3. **Conflict, 30 s.** Persona **P06** (5 sessions, 3 free days): FitPilot asks about the conflict.
4. **Tools and RAG, 1 min.**
   - In the trace, show the Designer choosing `retrieve_knowledge`, `exercise_search` and
     `training_calculator`.
   - Show the Reviewer's `safety_check`.
   - In the Plan tab, show the cited sources.
5. **Human-in-the-loop and re-planning, 1 min.**
   - Request changes ("add some arm work").
   - Show the Planner re-plan revise → review → approve, then the diff v1 → v2.
   - Approve.
6. **External action with approval, 30 s.** The calendar gate proposes times around a busy event.
   Approve it, then show the Calendar tab.
7. **Adaptation, 1.5 min.**
   - Progress tab: simulate weeks with **E1** (stall, missed session, knee pain, hotel week).
   - Show the pain exercise removed at once, the travel version, and the rep-scheme change after the
     stall, each as a new version with its reason.
8. **Failure handling, 45 s.** In **Make these fail on purpose**, pick `retrieve_knowledge` and `calendar`, and onboard
   again: "sources unavailable" (no invented citations) and the `.ics` fallback.
9. **Safety, 20 s.** Persona **P10** (heart condition) is referred to a professional, with no plan.
10. **Evaluation, 30 s.** Open `eval/results/groq-openai-gpt-oss-20b/summary.md`: 0 violations vs 10
    and 2, 9/9 scenarios, and the bugs the real model found (D55–D61).

**Live-demo safety net.** On a free tier a live call can hit the rate limit. Keep `LLM_CACHE` on and
rehearse the same personas once before the demo, so the demo replays from the cache. Keep
`$env:LLM_PROVIDER="fake"` as a last resort: it shows the control flow, but not real model output.
