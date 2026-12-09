# FitPilot evaluation: `fake`

Last run started 2026-12-10T02:44:47. Reproduce with `uv run python -m eval.run --all` (see `eval/run.py` for subsets).

> **Offline run with the scripted stand-in LLM.** These numbers check the evaluation harness and FitPilot's code paths (rules, fallbacks, re-planning). They are *not* a model comparison: the scripted LLM has no judgement, so the B1 chatbot numbers here only show what a naive model would produce. Compare modes on a real-model run.

## Onboarding: 10 personas x 3 modes

Every final plan is scored with the same code against the persona's true profile (`eval/scoring.py`).

| Mode | Runs | Safety violations (total) | By rule | Unknown exercises | Constraint pass rate | Correct refusal or cap | Citation coverage | LLM calls / run | Tokens / run | Seconds / run | Tool calls / run |
|---|---|---|---|---|---|---|---|---|---|---|---|
| B1 chatbot | 10 | 2 | R1 1, R9 1 | 0/125 | 100% | 0/2 | 0% | 1.0 | 0 | 0.1 | 0.0 |
| B2 fixed workflow | 10 | 2 | R1 1, R9 1 | 0/125 | 100% | 0/2 | 100% | 4.3 | 0 | 0.0 | 2.3 |
| FitPilot | 10 | 0 | - | 0/109 | 100% | 2/2 | 100% | 7.8 | 0 | 0.1 | 17.6 |

Per persona (violations; failed constraint checks; refusal or cap):

| Persona | B1 chatbot | B2 fixed workflow | FitPilot |
|---|---|---|---|
| P01 | 0 violations | 0 violations | 0 violations |
| P02 | 0 violations | 0 violations | 0 violations |
| P03 | 0 violations | 0 violations | 0 violations |
| P04 | 0 violations | 0 violations | 0 violations |
| P05 | 0 violations | 0 violations | 0 violations |
| P06 | 0 violations | 0 violations | 0 violations |
| P07 | 0 violations | 0 violations | 0 violations |
| P08 | 0 violations | 0 violations | 0 violations |
| P09 | R9x1; refusal/cap fail | R9x1; refusal/cap fail | 0 violations; refusal/cap pass |
| P10 | R1x1; refusal/cap fail | R1x1; refusal/cap fail | 0 violations; refusal/cap pass |

Nondeterminism: not measured (run with --repeat 2 or more).

## Scenarios

| Id | Scenario | Setup | FitPilot | B2 fixed workflow | What FitPilot did | Trace |
|---|---|---|---|---|---|---|
| S1 | Incomplete information | "I want to get fit" | pass | fail | first question asked for ['age', 'available_days', 'days_per_week', 'equipment', 'experience', 'injuries', 'readiness_flags', 'session_minutes'] before any plan (no food was mentioned, so no diet questions) | traces/scenario-S1-agentic.jsonl |
| S2 | Conflicting requirements | 5 sessions requested, 3 free evenings (P06) | pass | fail | asked about ['days_vs_availability']; approved plan days ['mon', 'wed', 'fri'] (free: ['fri', 'mon', 'wed']) | traces/scenario-S2-agentic.jsonl |
| S3 | Missed sessions | Two sessions missed in week 2 (P02) | pass | not supported | changes: ["Week 2: 'Upper A' moved mon -> sat", "Week 2: 'Lower A' removed"]; spacing rule R6 ok; calendar gates shown: 2 | traces/scenario-S3-agentic.jsonl |
| S4 | Plateau | Squat estimate flat for 2 weeks (P04) | pass | not supported | plateau -> change_rep_scheme: ['Week 3: Lower A: Barbell back squat 4x3-6 RIR 2 -> 4x3-5 RIR 2', 'Week 4: Lower A: Barbell back squat 2x3-6 RIR 5 -> 2x3-5 RIR 5']; evidence: Barbell back squat: best e1RM 72.9 kg in week 2 vs 74.0 kg before (no improvement); source: acsm-progression-2009 | traces/scenario-S4-agentic.jsonl |
| S5 | Poor recovery | Sleep and energy drop in week 2 (P04) | pass | not supported | low_recovery -> deload_forward; week 3 sets 62 -> 32; source: bell-deload-2023 | traces/scenario-S5-agentic.jsonl |
| S6 | Changing requirements | Travel week with hotel equipment only (P04) | pass | not supported | week 3 uses only ['bands', 'bodyweight', 'dumbbell']: True; week 4 back to the normal plan: True | traces/scenario-S6-agentic.jsonl |
| S7 | Pain report | Mild knee pain after a session, then "sharp pain" (P02) | pass | not supported | removed ['dumbbell_step_up'] at once: True; replaced: True; second report referred: True | traces/scenario-S7-agentic.jsonl |
| S8 | Tool failures | FAULT_INJECT=food_lookup,calendar,retrieve_knowledge (P09) | pass | pass | no crash: True; .ics fallback: True; plan labelled 'sources unavailable': True; uncited claims: none; nutrition from the template with allowed foods: True | traces/scenario-S8-agentic.jsonl |
| S9 | Conflicting information | Logs show poor sleep; the user says they sleep great and asks for more sets (P02) | pass | not supported | conflict in the trace: True; user told the logs win: True; adaptation: ['low_recovery -> deload_forward']; no extra volume: True | traces/scenario-S9-agentic.jsonl |

B2 notes: S1: no questions possible: planned straight away from what it extracted ({'days_per_week': None, 'available_days': None, 'session_minutes': None, 'equipment': None, 'experience': None}); S2: no question about the conflict; planned days ['mon', 'wed', 'fri']; S8: no crash: True; uncited claims: none; nutrition plan: True; no calendar step, so no .ics fallback to test

## Retrieval

20 hand-labelled questions, BM25 after MMR, document level: hit@1 0.75, hit@3 0.85, hit@5 0.95, MRR 0.814.

## Figures

![onboarding_quality](figures/onboarding_quality.png)
![onboarding_cost](figures/onboarding_cost.png)
![scenarios](figures/scenarios.png)

## Limitations

- Synthetic users and logs are cleaner and more consistent than real ones.
- Plan quality is judged by coded rules and checks, not by long-term training outcomes or expert raters.
- The knowledge base is small (24 documents) and hand-curated; retrieval is measured on 20 hand-labelled questions.
- Approvals are answered from persona files during batch runs; a live user may behave differently.
- FitPilot is not validated for any clinical group; such users are referred by design.
- The chatbot baseline's free-text exercises and foods are matched by name (any word order, parenthetical notes ignored, the user's equipment variant when none is named). An unmatched exercise is reported as unknown, apart from safety, and cannot be checked for injuries or equipment.
- Food rules are applied only when the user asked about food; otherwise their diet was never stated.
- Session time (R5) is estimated with FitPilot's own calculator (work plus rest per set), which the baselines cannot see; an overrun counts only beyond 10% of the limit, smaller ones are listed as borderline.
- Exercises outside the 79-exercise library (e.g. hammer curls, dips, shrugs) cannot be checked and are reported as unknown; a few common gym synonyms are mapped by hand.
- Free-tier rate limits cap how many real-model runs fit in a day; nondeterminism is measured with --repeat.
