---
id: mifflin-energy-1990
title: "A new predictive equation for resting energy expenditure in healthy individuals (Mifflin et al., 1990) - summary"
url: "https://doi.org/10.1093/ajcn/51.2.241"
doc_type: nutrition
publisher: "American Journal of Clinical Nutrition 51(2)"
year: 1990
verified: false
---
# Estimating energy needs (Mifflin-St Jeor)

## The equation
Resting energy expenditure (kcal/day) = 10 x weight (kg) + 6.25 x height (cm) - 5 x age (years)
+ 5 for men, or - 161 for women.

## Accuracy
The equation estimates resting energy expenditure in healthy adults; it is an estimate, and
individual values can differ by roughly 10% or more. Later comparisons found it among the more
accurate prediction equations for adults.

## Total daily energy
Total daily energy expenditure is estimated by multiplying resting energy by an activity
factor. FitPilot uses 1.375 for 1-2 training days per week, 1.465 for 3-4 days and 1.55 for 5-6
days.

## How FitPilot uses it
The calculation is done in code by the energy_calculator tool, never by the language model.
Because it is an estimate, FitPilot tells users to adjust the target after 2-3 weeks based on
body weight trend.
