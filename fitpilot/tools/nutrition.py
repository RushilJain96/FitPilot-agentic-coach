"""Nutrition tools: energy targets, food lookup, meal macros and portion scaling.

Every number here is computed by code (DECISIONS D33). The Nutrition Coach LLM only *chooses*:
the size of the deficit or surplus, the protein level, and which foods go in which meal. The rule
engine (R8, R9, R12) then checks the result.

Food values in data/foods.csv are rounded, approximate per-100 g values in the style of USDA
FoodData Central, entered by hand and not individually verified (see README).
"""
from __future__ import annotations

import csv
import math
from functools import lru_cache

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from fitpilot.core.config import DATA_DIR, fault_injected
from fitpilot.core.state import MacroLine, Meal, MealPlanMeal, Targets, UserProfile

DEFAULT_ADJUSTMENT = {"fat_loss": -20.0, "muscle_gain": 10.0, "strength": 5.0, "general_fitness": 0.0}
MAX_DEFICIT_PCT = 25.0
MAX_SURPLUS_PCT = 20.0
MAX_WEEKLY_LOSS_FRACTION = 0.01          # 1% of body weight per week (R9)
PROTEIN_RANGE = (1.4, 2.2)               # g/kg (R12)
PROTEIN_DEFAULT = 1.6
KCAL_PER_KG = 7700                       # approximate energy in 1 kg of body-weight change
FLOOR = {"female": 1200, "male": 1500}
DIET_ALLOWS = {"vegan": {"vegan"}, "vegetarian": {"vegan", "vegetarian"},
               "pescatarian": {"vegan", "vegetarian", "pescatarian"},
               "omnivore": {"vegan", "vegetarian", "pescatarian", "omnivore"}}
NUTRITION_PROFILE_FIELDS = ["age", "sex", "height_cm", "weight_kg"]


# ---------------------------------------------------------------- foods
@lru_cache
def foods() -> dict[str, dict]:
    out = {}
    with open(DATA_DIR / "foods.csv", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            for k in ("kcal", "protein_g", "carbs_g", "fat_g"):
                row[k] = float(row[k])
            row["allergens"] = [a for a in row["allergens"].split(";") if a]
            out[row["id"]] = row
    return out


def food_allowed(food: dict, p: UserProfile) -> tuple[bool, str]:
    diet = p.diet_type or "omnivore"
    if food["diet"] not in DIET_ALLOWS[diet]:
        return False, f"not {diet}"
    for avoid in p.foods_to_avoid or []:
        a = avoid.lower().strip().replace(" ", "_")
        a_singular = a[:-1] if a.endswith("s") else a
        if a in food["allergens"] or a_singular in food["allergens"] or a_singular in food["id"] \
                or a_singular in food["name"].lower():
            return False, f"user avoids {avoid}"
    return True, ""


def lookup(p: UserProfile, roles: list[str] | None = None, query: str | None = None, limit: int = 10) -> dict:
    results: dict[str, list[dict]] = {}
    excluded = 0
    for f in foods().values():
        if roles and f["role"] not in roles:
            continue
        if query and query.lower() not in f["name"].lower() and query.lower() not in f["id"]:
            continue
        ok, _ = food_allowed(f, p)
        if not ok:
            excluded += 1
            continue
        bucket = results.setdefault(f["role"], [])
        if len(bucket) < limit:
            bucket.append({"id": f["id"], "name": f["name"], "per_100g": {
                "kcal": f["kcal"], "protein": f["protein_g"], "carbs": f["carbs_g"], "fat": f["fat_g"]}})
    return {"results": results, "excluded_for_diet_or_avoid_list": excluded}


# ---------------------------------------------------------------- energy targets
def bmr_mifflin(p: UserProfile) -> float:
    base = 10 * p.weight_kg + 6.25 * p.height_cm - 5 * p.age
    return base + (5 if p.sex == "male" else -161)


def activity_factor(training_days: int) -> float:
    return 1.375 if training_days <= 2 else (1.465 if training_days <= 4 else 1.55)


def compute_targets(p: UserProfile, training_days: int, adjustment_pct: float | None = None,
                    protein_g_per_kg: float | None = None) -> Targets:
    missing = [f for f in NUTRITION_PROFILE_FIELDS if getattr(p, f) is None]
    if missing:
        raise ValueError(f"profile is missing {missing}")
    adj = DEFAULT_ADJUSTMENT[p.goal or "general_fitness"] if adjustment_pct is None else float(adjustment_pct)
    ppk = PROTEIN_DEFAULT if protein_g_per_kg is None else float(protein_g_per_kg)
    bmr = bmr_mifflin(p)
    factor = activity_factor(training_days)
    tdee = bmr * factor
    kcal = round(tdee * (1 + adj / 100))
    protein = round(ppk * p.weight_kg)
    fat = round(max(0.25 * kcal / 9, 0.6 * p.weight_kg))
    carbs = max(0, round((kcal - 4 * protein - 9 * fat) / 4))
    return Targets(bmr=round(bmr), tdee=round(tdee), activity_factor=factor, adjustment_pct=adj, kcal=kcal,
                   protein_g=protein, fat_g=fat, carbs_g=carbs, protein_g_per_kg=round(ppk, 2),
                   weekly_change_kg=round((kcal - tdee) * 7 / KCAL_PER_KG, 2),
                   floor_kcal=FLOOR.get(p.sex or "", 1500))


def target_warnings(t: Targets, p: UserProfile) -> list[str]:
    """The same limits the rule engine enforces, reported early so the agent can self-correct."""
    w = []
    if t.kcal < t.floor_kcal:
        w.append(f"below the calorie floor of {t.floor_kcal} kcal (R8)")
    if -t.adjustment_pct > MAX_DEFICIT_PCT:
        w.append(f"deficit {-t.adjustment_pct:.0f}% is above the {MAX_DEFICIT_PCT:.0f}% maximum (R9)")
    if -t.weekly_change_kg > MAX_WEEKLY_LOSS_FRACTION * p.weight_kg + 1e-9:
        w.append(f"planned loss {-t.weekly_change_kg} kg/week is above 1% of body weight "
                 f"({MAX_WEEKLY_LOSS_FRACTION * p.weight_kg:.2f} kg) (R9)")
    if t.adjustment_pct > MAX_SURPLUS_PCT:
        w.append(f"surplus above {MAX_SURPLUS_PCT:.0f}%")
    if not PROTEIN_RANGE[0] <= t.protein_g_per_kg <= PROTEIN_RANGE[1]:
        w.append(f"protein {t.protein_g_per_kg} g/kg is outside {PROTEIN_RANGE[0]}-{PROTEIN_RANGE[1]} g/kg (R12)")
    return w


def safe_targets(p: UserProfile, training_days: int) -> Targets:
    """Goal default, then clamped to every limit (used for suggestions and the fallback)."""
    t = compute_targets(p, training_days)
    adj = max(t.adjustment_pct, -MAX_DEFICIT_PCT)
    max_loss_kcal_day = MAX_WEEKLY_LOSS_FRACTION * p.weight_kg * KCAL_PER_KG / 7
    adj = max(adj, -100 * max_loss_kcal_day / t.tdee)
    if t.tdee * (1 + adj / 100) < t.floor_kcal:
        adj = 100 * (t.floor_kcal / t.tdee - 1)
    return compute_targets(p, training_days, math.ceil(adj * 10) / 10, PROTEIN_DEFAULT)


# ---------------------------------------------------------------- meals
def _line(fid: str, grams: float) -> MacroLine:
    f = foods()[fid]
    k = grams / 100
    return MacroLine(food_id=fid, name=f["name"], grams=grams, kcal=round(f["kcal"] * k, 1),
                     protein_g=round(f["protein_g"] * k, 1), carbs_g=round(f["carbs_g"] * k, 1),
                     fat_g=round(f["fat_g"] * k, 1))


def scale_portions(items: list[tuple[str, float]], kcal: float, protein: float) -> list[float]:
    """Scale protein foods to hit the protein target and the other foods to hit the energy target."""
    grams = [g for _, g in items]
    prot_idx = [i for i, (fid, _) in enumerate(items) if foods()[fid]["role"] == "protein"]
    other_idx = [i for i in range(len(items)) if i not in prot_idx]

    def tot(idx, key):
        return sum(foods()[items[i][0]][key] * grams[i] / 100 for i in idx)

    def cap(i):
        return 40.0 if foods()[items[i][0]]["role"] == "fat" and foods()[items[i][0]]["kcal"] > 500 else 500.0

    for _ in range(8):
        p_from_p, p_from_o = tot(prot_idx, "protein_g"), tot(other_idx, "protein_g")
        if prot_idx and p_from_p > 0:
            f = min(max((protein - p_from_o) / p_from_p, 0.5), 3.0)
            for i in prot_idx:
                grams[i] = min(max(grams[i] * f, 10.0), cap(i))
        k_from_p, k_from_o = tot(prot_idx, "kcal"), tot(other_idx, "kcal")
        if other_idx and k_from_o > 0:
            f = min(max((kcal - k_from_p) / k_from_o, 0.3), 3.0)
            for i in other_idx:
                grams[i] = min(max(grams[i] * f, 5.0), cap(i))
    return [max(5.0, round(g / 5) * 5) for g in grams]


def build_meals(meals: list[Meal], t: Targets, p: UserProfile) -> tuple[list[MealPlanMeal], dict, list[str]]:
    notes, flat = [], []
    for mi, meal in enumerate(meals):
        for item in meal.items:
            food = foods().get(item.food_id)
            if food is None:
                notes.append(f"dropped unknown food '{item.food_id}'")
                continue
            ok, why = food_allowed(food, p)
            if not ok:
                notes.append(f"dropped {item.food_id}: {why}")
                continue
            flat.append((mi, item.food_id, max(item.grams, 10.0)))
    grams = scale_portions([(fid, g) for _, fid, g in flat], t.kcal, t.protein_g) if flat else []
    out = [MealPlanMeal(name=m.name, items=[]) for m in meals]
    for (mi, fid, _), g in zip(flat, grams):
        out[mi].items.append(_line(fid, g))
    out = [m for m in out if m.items]
    for m in out:
        m.kcal = round(sum(x.kcal for x in m.items))
        m.protein_g = round(sum(x.protein_g for x in m.items), 1)
    totals = {k: round(sum(getattr(x, k) for m in out for x in m.items), 1)
              for k in ("kcal", "protein_g", "carbs_g", "fat_g")}
    return out, totals, notes


def grocery_list(meals: list[MealPlanMeal], days: int = 7) -> list[dict]:
    total: dict[str, float] = {}
    for m in meals:
        for x in m.items:
            total[x.food_id] = total.get(x.food_id, 0) + x.grams * days
    return [{"food_id": fid, "name": foods()[fid]["name"], "grams_per_week": int(math.ceil(g / 50) * 50)}
            for fid, g in sorted(total.items(), key=lambda kv: -kv[1])]


# ---------------------------------------------------------------- tools
class EnergyArgs(BaseModel):
    adjustment_pct: float | None = Field(None, description="Energy change vs maintenance in %, e.g. -20, 0, +10. "
                                                           "Omit for the goal default")
    protein_g_per_kg: float | None = Field(None, description="Protein in g per kg body weight; omit for 1.6")


def make_energy_calculator_tool(p: UserProfile, training_days: int) -> StructuredTool:
    def energy_calculator(adjustment_pct: float | None = None, protein_g_per_kg: float | None = None) -> dict:
        if fault_injected("energy_calculator"):
            return {"ok": False, "error": "energy calculator unavailable (injected fault)"}
        try:
            t = compute_targets(p, training_days, adjustment_pct, protein_g_per_kg)
            safe = safe_targets(p, training_days)
        except ValueError as exc:
            return {"ok": False, "error": str(exc)}
        return {"ok": True, "targets": t.model_dump(), "warnings": target_warnings(t, p),
                "safe_default": {"adjustment_pct": safe.adjustment_pct, "kcal": safe.kcal,
                                 "protein_g_per_kg": safe.protein_g_per_kg},
                "limits": {"floor_kcal": t.floor_kcal, "max_deficit_pct": MAX_DEFICIT_PCT,
                           "max_loss_kg_per_week": round(MAX_WEEKLY_LOSS_FRACTION * p.weight_kg, 2),
                           "protein_g_per_kg_range": list(PROTEIN_RANGE)}}

    return StructuredTool.from_function(
        energy_calculator, name="energy_calculator", args_schema=EnergyArgs,
        description=("Compute resting and daily energy (Mifflin-St Jeor x activity from the training days), "
                     "the calorie and macro targets for a chosen deficit/surplus and protein level, and any "
                     "safety-limit warnings."))


class FoodArgs(BaseModel):
    roles: list[str] = Field(default_factory=list,
                             description="Food groups: protein, carb, fat, veg, fruit, dairy. Empty = all")
    query: str | None = Field(None, description="Optional name filter, e.g. 'tofu'")


def make_food_lookup_tool(p: UserProfile) -> StructuredTool:
    def food_lookup(roles: list[str] | None = None, query: str | None = None) -> dict:
        if fault_injected("food_lookup"):
            return {"ok": False, "error": "food database unavailable (injected fault)", "results": {}}
        return {"ok": True, "diet": p.diet_type or "omnivore", **lookup(p, roles or None, query)}

    return StructuredTool.from_function(
        food_lookup, name="food_lookup", args_schema=FoodArgs,
        description=("Foods the user can eat (diet and avoid-list applied automatically) with approximate "
                     "macros per 100 g. Use the returned ids verbatim in meals."))
