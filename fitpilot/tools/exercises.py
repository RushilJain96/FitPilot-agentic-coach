"""exercise_search: structured search over the hand-tagged exercise library.

Safety by construction: when the tool is handed to the LLM it is *bound to the user*, so the
equipment filter and the injury exclusions come from the profile, not from the model. The
LLM can narrow a search (pattern, muscle, extra exclusions) but can never widen it.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Literal

import yaml
from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from fitpilot.core.config import DATA_DIR, fault_injected, settings
from fitpilot.core.state import UserProfile

Pattern = Literal["squat", "hinge", "lunge", "glute", "knee_extension", "knee_flexion", "horizontal_push",
                  "vertical_push", "horizontal_pull", "vertical_pull", "lateral_delt", "rear_delt",
                  "biceps", "triceps", "core", "calves", "conditioning"]


@lru_cache
def library() -> dict[str, dict]:
    items = yaml.safe_load((DATA_DIR / "exercises.yaml").read_text(encoding="utf-8"))
    return {ex["id"]: ex for ex in items}


def get(exercise_id: str) -> dict | None:
    return library().get(exercise_id)


def excluded_tags(profile: UserProfile) -> list[str]:
    tag_map = settings()["injury_tags"]
    tags: set[str] = set()
    for inj in profile.injuries or []:
        tags.update(tag_map.get(inj.area, []))
    return sorted(tags)


def available_equipment(profile: UserProfile) -> set[str]:
    return set(profile.equipment or []) | {"bodyweight"}


def search(pattern: str | None = None, equipment: set[str] | None = None, exclude_tags: list[str] | None = None,
           muscle: str | None = None, level: str | None = None, k: int = 8) -> dict:
    """Plain function: returns {"ok", "error", "results"} and never raises."""
    if fault_injected("exercise_search"):
        return {"ok": False, "error": "exercise library unavailable (injected fault)", "results": []}
    exclude = set(exclude_tags or [])
    results = []
    for ex in library().values():
        if pattern and ex["pattern"] != pattern:
            continue
        if equipment is not None and not set(ex["equipment"]) <= equipment:
            continue
        if exclude & set(ex["tags"]):
            continue
        if muscle and muscle not in ex["primary"] + ex["secondary"]:
            continue
        if level == "beginner" and ex["level"] != "beginner":
            continue
        results.append(ex)
    # beginner-friendly first, then fewer joint tags (lower risk) first
    results.sort(key=lambda e: (e["level"] != "beginner", len(e["tags"]), e["id"]))
    compact = [{"id": e["id"], "name": e["name"], "pattern": e["pattern"], "primary": e["primary"],
                "equipment": e["equipment"], "level": e["level"], "tags": e["tags"]} for e in results[:k]]
    return {"ok": True, "error": None, "count": len(results), "results": compact}


class ExerciseSearchArgs(BaseModel):
    patterns: list[Pattern] = Field(description="Movement patterns to search, e.g. every slot of the split at once")
    muscle: str | None = Field(None, description="Optional target muscle, e.g. quads, back, chest")
    beginner_only: bool = Field(False, description="Only beginner-level exercises")
    extra_exclude_tags: list[str] = Field(default_factory=list,
                                          description="Extra joint tags to avoid, e.g. spinal_load")


def make_exercise_search_tool(profile: UserProfile) -> StructuredTool:
    equipment = available_equipment(profile)
    base_exclude = excluded_tags(profile)

    def exercise_search(patterns: list[str], muscle: str | None = None, beginner_only: bool = False,
                        extra_exclude_tags: list[str] | None = None) -> dict:
        if fault_injected("exercise_search"):
            return {"ok": False, "error": "exercise library unavailable (injected fault)", "results": {}}
        results = {}
        for pattern in patterns:
            res = search(pattern=pattern, equipment=equipment,
                         exclude_tags=base_exclude + list(extra_exclude_tags or []), muscle=muscle,
                         level="beginner" if beginner_only else None, k=6)
            # compact: equipment is already filtered, so ids, names, muscles and tags are enough
            results[pattern] = [{"id": r["id"], "name": r["name"], "primary": r["primary"], "tags": r["tags"]}
                                for r in res["results"]]
        return {"ok": True, "error": None, "excluded_tags": base_exclude, "results": results}

    return StructuredTool.from_function(
        exercise_search, name="exercise_search", args_schema=ExerciseSearchArgs,
        description=("Find exercises the user can safely do, for one or more movement patterns in one call "
                     "(equipment and injury exclusions are applied automatically). Use the returned ids verbatim."))
