---
id: joint-modification
title: "FitPilot internal guidance: training around joint discomfort"
url: "internal://fitpilot/joint-modification"
doc_type: safety
publisher: "FitPilot project"
year: 2026
verified: false
---
# Training around joint discomfort (internal guidance)

## Scope
This is FitPilot's own design guidance, not a clinical source. It applies only to mild,
non-acute discomfort that the user already manages in daily life. Acute injuries, swelling,
sharp pain, numbness or pain after a recent operation are referred to a physiotherapist or
doctor.

## Principle
Instead of removing all training for a region, FitPilot avoids movement features that commonly
aggravate it and keeps training the rest of the body.

## Mappings used by the exercise library
- Knee: avoid deep knee flexion under load and jumping or impact; prefer box squats to a
  comfortable depth, hip hinges, glute bridges and machine leg curls.
- Shoulder: avoid overhead pressing and loaded shoulder extension such as dips; prefer neutral
  grip pressing, rows and landmine variations.
- Lower back: avoid heavy spinal loading; prefer supported rows, machine and single-leg work.
- Wrist and elbow: prefer neutral grips and machines.

## Rule
If an exercise aggravates pain during or after the session, the user should stop it and tell
FitPilot; the program is then revised (rule R4 enforces these exclusions in code).
