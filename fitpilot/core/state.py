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
                    "progress_analyst", "human", "user"]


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
                   "plan_nutrition", "review_plan", "approve_plan"]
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
                  "conflict", "adaptation_proposal", "info"]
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
    citations: list[str] = Field(default_factory=list)


class WeekPlan(BaseModel):
    week: int
    focus: str
    sessions: list[Session]


class TrainingBlock(BaseModel):
    version: int
    split_id: str
    rationale: str
    sessions: list[Session]            # week-1 template
    weeks: list[WeekPlan]
    changes_made: list[str] = Field(default_factory=list)
    citations: list[str] = Field(default_factory=list)
    created_by: str = "program_designer"
    degraded: bool = False             # True when built by the code fallback, not the LLM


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
    review: SafetyReview | None
    review_count: int
    approved_version: int | None
    pending: Pending | None
    chat: Annotated[list[ChatMsg], operator.add]
    trace: Annotated[list[TraceEvent], operator.add]


# Every class the checkpointer may rebuild from disk (see DECISIONS D19).
STATE_CLASSES = [Injury, UserProfile, ProfileExtraction, Conflict, IntakeState, Task, TaskProposal,
                 PlanPatch, AgentMessage, Pending, PlannedExercise, Session, ProgramDraft, WeekPlan,
                 TrainingBlock, Violation, SafetyReview, ReviewExplanation, ChatMsg, TraceEvent]
