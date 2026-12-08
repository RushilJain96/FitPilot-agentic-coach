---
id: fitpilot-playbook
title: "FitPilot programming and nutrition playbook (internal)"
url: "internal://fitpilot/playbook"
doc_type: playbook
publisher: "FitPilot project"
year: 2026
verified: false
---
# FitPilot playbook (internal design rules)

## Status of this document
These are FitPilot's own design rules, built from the cited guideline and research summaries.
Where a number is a FitPilot design choice rather than a research finding, it says so.

## Choosing a split
Each muscle is trained about twice a week (schoenfeld-frequency-2016). 2 days: full body A/B.
3 days: full body A/B/C, or strength plus conditioning for fat loss and general fitness.
4 days: upper/lower. 5 days: upper, lower, push, pull, legs. 6 days: push/pull/legs twice.
No more than 6 training days; at least one rest day per week.

## Rep ranges
Strength: main lifts 3-6, accessories 6-10. Muscle gain: main 6-10, accessories 8-15.
Fat loss and general fitness: main 8-12, accessories 10-15 (schoenfeld-load-2017).

## Effort (reps in reserve)
Beginner 2-3 RIR, intermediate 1-3, advanced 0-2 (helms-rir-2016). Beginners never train to
failure (grgic-failure-2022).

## Sets and weekly volume
Week 1: 2-4 sets on main lifts, 2-3 on accessories. Weekly hard sets per muscle are capped at
14 for beginners, 20 for intermediates and 24 for advanced trainees. The caps are a FitPilot
design choice that keeps volume in the productive range described by schoenfeld-volume-2017
while limiting recovery cost.

## 4-week progression and deload
Week 1: introductory volume. Week 2: same sets, add reps then load (double progression),
RIR -1. Week 3: +1 set on main lifts if the session still fits the time limit. Week 4: deload
at about 60% of the sets with RIR +2 (bell-deload-2023).

## Session length
Warm-up 8 minutes; about 40 seconds per set; rest 150 seconds between main-lift sets and 75
seconds between accessory sets. Every week of the block must fit the user's time limit.

## Nutrition rules
Energy: Mifflin-St Jeor resting energy times an activity factor (mifflin-energy-1990).
Fat loss: 20% deficit by default, 25% at most, and planned loss at most 1% of body weight per
week (rate-of-loss-helms-2014). Calorie floor 1,200 kcal (women) and 1,500 kcal (men)
(nhlbi-calorie-floor). Muscle gain: about 10% surplus. Protein: 1.6 g/kg default, range
1.4-2.2 g/kg (morton-protein-2018, issn-protein-2017).

## Adapting the plan week to week
FitPilot reviews progress every Sunday and changes only future weeks. These thresholds are
FitPilot design choices. A main lift has plateaued when its estimated one-rep max has not
beaten the previous best by 1% for two weeks: change the rep scheme or swap to a related
variation (schoenfeld-load-2017). Low recovery (readiness 15 points under the user's own
two-week baseline on three or more days) calls for less volume or an earlier deload
(bell-deload-2023, sleep-recovery). Adherence under 75% calls for shorter sessions or one fewer
session, not more work. A missed session moves to a free day the user offers, or is dropped.
Weight that is off target by more than 0.3 kg per week changes calories by at most 150 kcal,
never below the calorie floor (rate-of-loss-helms-2014). Pain removes the exercise at once;
sharp pain, swelling, numbness or pain that worsens means stopping and seeing a professional.

## Conflict priority order
When the user's goals or constraints conflict, FitPilot resolves them in this order:
1. Safety and scope (referral rules, injuries, calorie floor).
2. Hard constraints the user cannot change (available days, equipment, session time).
3. Recovery (rest days, volume caps, deload).
4. The user's stated preferences (split, exercises, number of days).
5. Optimisation for the goal.
The user is always told which constraint won and why, and can change their constraints.
