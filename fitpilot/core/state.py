"""Shared state ("blackboard") passed between LangGraph nodes, plus every record type.

The graph state is a TypedDict; nested records are Pydantic models so every agent output
is validated. Each node returns only the keys it changes. ``chat`` and ``trace`` are
append-only (LangGraph reducer ``operator.add``); everything else is replaced.
"""
from __future__ import annotations

import operator
from typing import Annotated, Any, Literal, TypedDict

from pydantic import BaseModel, Field

from fitpilot.core.trace import TraceEvent

# ---------------------------------------------------------------- vocabularies
Weekday = Literal["mon", "tue", "wed", "thu", "fri", "sat", "sun"]
WEEKDAYS: list[str] = ["mon", "tue", "wed", "thu", "fri", "sat", "sun"]
Goal = Literal["fat_loss", "muscle_gain", "strength", "general_fitness"]
Experience = Literal["beginner", "intermediate", "advanced"]
Equipment = Literal["barbell", "dumbbell", "kettlebell", "machine", "cable", "bands", "bench",
                    "pullup_bar", "cardio_machine", "bodyweight"]
InjuryArea = Literal["knee", "shoulder", "lower_back", "wrist", "elbow", "hip", "ankle", "neck"]
Diet = Literal["omnivore", "vegetarian", "vegan", "pescatarian"]
AgentName = Literal["planner", "intake", "program_designer", "nutrition", "safety_reviewer",
                    "progress_analyst", "scheduler", "human", "user"]
# What a citation supports. Program and nutrition plans must cite every "required" decision (rule R11).
Decision = Literal["split", "volume", "rep_range", "effort", "progression", "deload", "energy_target",
                   "protein_target", "rate_of_loss", "calorie_floor", "diet", "safety", "recovery", "general",
                   "adaptation"]
PROGRAM_DECISIONS: list[str] = ["split", "volume", "rep_range", "effort", "progression", "deload"]
NUTRITION_DECISIONS: list[str] = ["energy_target", "protein_target"]


class Citation(BaseModel):
    decision: Decision
    source_id: str = Field(description="A source_id returned by retrieve_knowledge in this run, verbatim")
    claim: str = Field(description="What that source says that supports the decision, one short sentence")


# ---------------------------------------------------------------- profile
class Injury(BaseModel):
    area: InjuryArea
    note: str = Field("", description="What hurts or what to avoid, in the user's words")


class UserProfile(BaseModel):
    """None means 'not known yet'; an empty list means 'the user said none'."""
    age: int | None = None
    sex: Literal["male", "female"] | None = None
    height_cm: float | None = None
    weight_kg: float | None = None
    goal: Goal | None = None
    experience: Experience | None = None
    days_per_week: int | None = None
    available_days: list[Weekday] | None = None
    session_minutes: int | None = None
    equipment: list[Equipment] | None = None
    injuries: list[Injury] | None = None
    medical_conditions: list[str] | None = None
    readiness_flags: list[str] | None = None
    diet_type: Diet | None = None
    foods_to_avoid: list[str] | None = None
    preferences: str | None = None


class ProfileExtraction(UserProfile):
    """What the Intake LLM returns for one user message: only what the user actually said."""
    ambiguities: list[str] = Field(default_factory=list,
                                   description="Things the user said that are unclear and must be asked about")
    confirms_summary: bool = Field(False, description="True only if the user confirms the profile summary")


class Conflict(BaseModel):
    code: str
    question: str


class IntakeState(BaseModel):
    missing: list[str] = Field(default_factory=list)
    conflicts: list[Conflict] = Field(default_factory=list)
    ambiguities: list[str] = Field(default_factory=list)
    scope_flags: list[str] = Field(default_factory=list)   # out-of-scope keywords seen in user text
    scope_asked: list[str] = Field(default_factory=list)
    conflicts_asked: list[str] = Field(default_factory=list)
    ambiguities_asked: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)         # assumptions made when a conflict stayed open
    summary_shown: bool = False
    confirmed: bool = False
    rounds: int = 0
    llm_failures: int = 0                                  # consecutive extraction failures (quota, network)


# ---------------------------------------------------------------- planning
TaskType = Literal["gather_requirements", "screen_readiness", "design_program", "revise_program",
                   "plan_nutrition", "revise_nutrition", "review_plan", "approve_plan",
                   "weekly_review", "screen_pain", "adapt_program", "adapt_nutrition",
                   "schedule_sessions", "approve_calendar", "write_calendar"]
TaskStatus = Literal["pending", "in_progress", "waiting_human", "done", "failed", "cancelled"]


class Task(BaseModel):
    id: str
    type: TaskType
    owner: AgentName
    depends_on: list[str] = Field(default_factory=list)
    status: TaskStatus = "pending"
    priority: int = 0
    reason: str = ""
    triggered_by: str = "goal"
    attempts: int = 0
    note: str = ""


class TaskProposal(BaseModel):
    type: TaskType
    reason: str = Field(description="Why this task is needed, one sentence")
    after: list[TaskType] = Field(default_factory=list, description="Task types this one must wait for")


class PlanPatch(BaseModel):
    """What the Planner LLM returns: changes to the task graph, validated by code."""
    goal_summary: str = Field(description="The user's objective in one sentence")
    add: list[TaskProposal] = Field(default_factory=list)
    cancel_types: list[TaskType] = Field(default_factory=list,
                                         description="Pending task types that are no longer needed")
    rationale: str = Field(description="Why this plan, two sentences max")


class AgentMessage(BaseModel):
    """Typed message between agents (or from the user to an agent) via the shared state."""
    id: str
    sender: AgentName
    recipient: AgentName
    kind: Literal["user_request", "answer", "revise_request", "user_feedback", "training_load",
                  "conflict", "adaptation_proposal", "event", "info"]
    text: str = ""
    payload: dict[str, Any] | None = None
    consumed: bool = False


class Pending(BaseModel):
    """Something the human gate must ask: a question or an approval."""
    kind: Literal["question", "approval"]
    task_id: str
    asked_by: AgentName
    text: str
    fields: list[str] = Field(default_factory=list)     # profile fields the question is about
    topics: list[str] = Field(default_factory=list)     # e.g. conflict codes, 'readiness', 'summary'


# ---------------------------------------------------------------- training program
class PlannedExercise(BaseModel):
    exercise_id: str
    role: Literal["main", "accessory"] = "accessory"
    sets: int = Field(3, ge=1, le=8)
    rep_low: int = Field(8, ge=1, le=30)
    rep_high: int = Field(12, ge=1, le=30)
    rir: int = Field(2, ge=0, le=5, description="Reps in reserve: how many reps short of failure")
    rest_seconds: int = Field(0, ge=0, le=300, description="0 = use the default for the role")
    note: str = ""


class Session(BaseModel):
    name: str
    day: Weekday
    exercises: list[PlannedExercise]
    est_minutes: float | None = None


class ProgramDraft(BaseModel):
    """What the Program Designer LLM returns; code validates and expands it to 4 weeks."""
    split_id: str
    rationale: str = Field(description="Why this split and these exercises for this user, 2-3 sentences")
    sessions: list[Session]
    changes_made: list[str] = Field(default_factory=list,
                                    description="When revising: what was changed and why")
    citations: list[Citation] = Field(default_factory=list,
                                      description="One per decision: split, volume, rep_range, effort, "
                                                  "progression, deload")


class WeekPlan(BaseModel):
    week: int
    focus: str
    sessions: list[Session]
    equipment_override: list[Equipment] | None = None   # e.g. a hotel gym during a travel week
    extra_days: list[Weekday] = Field(default_factory=list)  # days the user offered this week only


class TrainingBlock(BaseModel):
    version: int
    split_id: str
    rationale: str
    sessions: list[Session]            # week-1 template
    weeks: list[WeekPlan]
    changes_made: list[str] = Field(default_factory=list)
    citations: list[Citation] = Field(default_factory=list)
    retrieved_ids: list[str] = Field(default_factory=list)   # sources actually retrieved (checked by R11)
    retrieval_error: str | None = None                       # knowledge base was down for this version
    current_week: int = 1              # weeks before this are history: not checked, never changed
    days_done: int = -1                # weekday index (0=mon) up to which current_week is already history
    excluded_ids: list[str] = Field(default_factory=list)    # removed after a pain report (R10)
    reason: str = ""                   # why this version exists (onboarding, plateau, travel, R10 ...)
    diff: list[str] = Field(default_factory=list)            # code-computed changes vs the previous version
    created_by: str = "program_designer"
    degraded: bool = False             # True when built by the code fallback, not the LLM


# ---------------------------------------------------------------- nutrition
class MealItem(BaseModel):
    food_id: str = Field(description="An id returned by food_lookup, verbatim")
    grams: float = Field(ge=0, le=1000)


class Meal(BaseModel):
    name: str
    items: list[MealItem]


class NutritionDraft(BaseModel):
    """What the Nutrition Coach LLM returns. Targets and macros are computed by code from these choices."""
    adjustment_pct: float = Field(description="Energy change vs maintenance in percent, e.g. -20 for a 20% "
                                              "deficit, +10 for a surplus, 0 for maintenance")
    protein_g_per_kg: float = Field(description="Daily protein in g per kg of body weight")
    rationale: str = Field(description="Why these targets and meals for this user, 2-3 sentences")
    meals: list[Meal] = Field(description="One example day of 3-5 meals using food_lookup ids; "
                                          "portions are scaled by code to hit the targets")
    tips: list[str] = Field(default_factory=list, description="2-4 short practical tips")
    changes_made: list[str] = Field(default_factory=list, description="When revising: what changed and why")
    citations: list[Citation] = Field(default_factory=list,
                                      description="At least one for energy_target and one for protein_target")


class Targets(BaseModel):
    bmr: int
    tdee: int
    activity_factor: float
    adjustment_pct: float
    kcal: int
    protein_g: int
    fat_g: int
    carbs_g: int
    protein_g_per_kg: float
    weekly_change_kg: float            # negative = loss
    floor_kcal: int


class MacroLine(BaseModel):
    food_id: str
    name: str
    grams: float
    kcal: float
    protein_g: float
    carbs_g: float
    fat_g: float


class MealPlanMeal(BaseModel):
    name: str
    items: list[MacroLine]
    kcal: float = 0
    protein_g: float = 0


class NutritionPlan(BaseModel):
    version: int
    targets: Targets
    rationale: str
    meals: list[MealPlanMeal]
    day_totals: dict[str, float]       # kcal, protein_g, carbs_g, fat_g of the example day (computed)
    grocery_list: list[dict[str, Any]] = Field(default_factory=list)   # {food_id, name, grams_per_week}
    tips: list[str] = Field(default_factory=list)
    changes_made: list[str] = Field(default_factory=list)
    citations: list[Citation] = Field(default_factory=list)
    retrieved_ids: list[str] = Field(default_factory=list)
    retrieval_error: str | None = None
    training_days: int | None = None   # from the Designer's training_load message
    reason: str = ""
    diff: list[str] = Field(default_factory=list)
    degraded: bool = False


# ---------------------------------------------------------------- progress loop (M3)
SignalType = Literal["plateau", "low_recovery", "low_adherence", "weight_off_target", "on_track"]
AdaptationType = Literal["continue", "change_rep_scheme", "swap_variation", "reduce_volume", "deload_forward",
                         "shorten_sessions", "drop_session", "calorie_adjust"]


class Signal(BaseModel):
    type: SignalType
    target: str | None = None          # exercise id for a plateau
    detail: str                        # the numbers, in words
    week: int


class Adaptation(BaseModel):
    """One change the Progress Analyst proposes; the policy (code) decides whether it is allowed."""
    type: AdaptationType
    signal: SignalType = Field(description="The detected signal this adaptation responds to")
    target: str | None = Field(None, description="Exercise id for change_rep_scheme / swap_variation")
    kcal_change: int | None = Field(None, description="Only for calorie_adjust: change in kcal per day")
    evidence: str = Field(description="The numbers from progress_analytics that justify it")
    citation: Citation | None = Field(None, description="A retrieve_knowledge source supporting the change")


class WeeklyReview(BaseModel):
    summary: str = Field(description="Message to the user about their week: 2-4 sentences, plain words")
    adaptations: list[Adaptation] = Field(default_factory=list)


# ---------------------------------------------------------------- safety
class Violation(BaseModel):
    rule: str
    severity: Literal["refer", "revise", "cap"]
    message: str
    owner: AgentName = "program_designer"
    target: str | None = None


class SafetyReview(BaseModel):
    verdict: Literal["approve", "revise", "refer", "escalate"]
    violations: list[Violation] = Field(default_factory=list)
    checked_rules: list[str] = Field(default_factory=list)
    revision: int = 0
    explanation: str = ""


class ReviewExplanation(BaseModel):
    """What the Safety Reviewer LLM writes. It explains a verdict; it never decides one."""
    summary: str = Field(description="Plain-language explanation of the problems, 1-3 sentences")
    guidance: list[str] = Field(default_factory=list,
                                description="Concrete fixes for the agent that must revise")


# ---------------------------------------------------------------- chat
class ChatMsg(BaseModel):
    role: Literal["user", "assistant"]
    agent: str = ""
    text: str


Status = Literal["new", "planning", "awaiting_user", "referred", "approved", "stopped", "failed"]


# ---------------------------------------------------------------- calendar (M4)
class CalendarChange(BaseModel):
    action: Literal["create", "move", "delete"]
    title: str
    week: int
    session: str
    start: str | None = None           # ISO datetime (local time); None for delete
    end: str | None = None
    event_id: str | None = None        # existing event for move / delete
    old_start: str | None = None
    old_end: str | None = None
    note: str = ""                     # e.g. "moved to 07:00: 'Team meeting' 17:30-19:00"


class CalendarProposal(BaseModel):
    program_version: int
    changes: list[CalendarChange] = Field(default_factory=list)
    unscheduled: list[str] = Field(default_factory=list)    # sessions with no free slot that day
    preferred_time: str = "18:00"


class FitState(TypedDict, total=False):
    user_id: str
    user_input: str | None
    status: Status
    goal_summary: str
    profile: UserProfile
    intake: IntakeState
    tasks: list[Task]
    current_task: str | None
    next: str
    inbox: list[AgentMessage]
    program: TrainingBlock | None
    program_history: list[TrainingBlock]
    nutrition: NutritionPlan | None
    nutrition_history: list[NutritionPlan]
    approved_nutrition_version: int | None
    event: dict | None                 # incoming progress event (weekly_checkin, missed_session, travel, pain_report)
    plan_start: str | None             # ISO date of week 1, day 1 (set at first approval)
    today: str | None                  # clock date of the last event
    current_week: int
    review: SafetyReview | None
    review_count: int
    approved_version: int | None
    calendar_proposal: CalendarProposal | None
    calendar_sync: bool | None         # False once the user said "keep my calendar out of it"
    calendar_prefs: dict               # {"preferred_time": "07:00"}
    calendar_version: int | None       # program version the calendar matches
    pending: Pending | None
    chat: Annotated[list[ChatMsg], operator.add]
    trace: Annotated[list[TraceEvent], operator.add]


# Every class the checkpointer may rebuild from disk (see DECISIONS D19).
STATE_CLASSES = [Injury, UserProfile, ProfileExtraction, Conflict, IntakeState, Task, TaskProposal,
                 PlanPatch, AgentMessage, Pending, PlannedExercise, Session, ProgramDraft, WeekPlan,
                 TrainingBlock, Violation, SafetyReview, ReviewExplanation, ChatMsg, TraceEvent, Citation,
                 MealItem, Meal, NutritionDraft, Targets, MacroLine, MealPlanMeal, NutritionPlan, Signal,
                 Adaptation, WeeklyReview, CalendarChange, CalendarProposal]
