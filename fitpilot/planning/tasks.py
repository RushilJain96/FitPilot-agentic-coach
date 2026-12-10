"""Task graph: catalogue, validator (invariants) and dispatcher.

Division of labour (see DECISIONS D02):
* the Planner LLM proposes *which* tasks are needed and why (a ``PlanPatch``);
* ``apply_patch`` validates the patch and enforces invariants, inserting any task an
  invariant requires and logging why;
* ``next_ready`` picks the highest-priority task whose dependencies are done.

So the LLM decides *what* to do; code guarantees the order is always safe.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from fitpilot.core.state import PlanPatch, Task

AVAILABLE_AGENTS = {"intake", "program_designer", "nutrition", "safety_reviewer", "human", "planner",
                    "progress_analyst", "scheduler"}


@dataclass(frozen=True)
class TaskSpec:
    owner: str
    priority: int
    description: str
    requires: tuple[str, ...] = ()      # these task types must exist and finish first
    reviewed: bool = False              # produces an artefact that must pass review_plan
    available: bool = True


CATALOG: dict[str, TaskSpec] = {
    "gather_requirements": TaskSpec("intake", 100, "Collect and confirm the user's profile, answer follow-ups"),
    "screen_readiness": TaskSpec("safety_reviewer", 95, "Apply readiness and scope rules R1-R3; refer if needed",
                                 requires=("gather_requirements",)),
    "design_program": TaskSpec("program_designer", 80, "Design a 4-week training block",
                               requires=("screen_readiness",), reviewed=True),
    "revise_program": TaskSpec("program_designer", 85, "Revise the training block after review or user feedback",
                               requires=("screen_readiness",), reviewed=True),
    "plan_nutrition": TaskSpec("nutrition", 75, "Set energy and protein targets and an example day of meals",
                               requires=("screen_readiness",), reviewed=True),
    "revise_nutrition": TaskSpec("nutrition", 84, "Revise the nutrition plan after review or user feedback",
                                 requires=("screen_readiness",), reviewed=True),
    "weekly_review": TaskSpec("progress_analyst", 90, "Weekly check-in: analyse the logs and propose adaptations "
                                                      "the policy allows (it adds adapt_* tasks itself)"),
    "screen_pain": TaskSpec("safety_reviewer", 98, "Rule R10 on a pain report: remove the exercise now, or refer "
                                                   "the user on red flags"),
    "adapt_program": TaskSpec("program_designer", 83, "Change the coming weeks of the current block (missed session, "
                                                      "travel week, adaptation, replacing removed exercises)",
                              reviewed=True),
    "adapt_nutrition": TaskSpec("nutrition", 82, "Adjust the calorie target of the current nutrition plan",
                                reviewed=True),
    "review_plan": TaskSpec("safety_reviewer", 70, "Run safety rules on the newest plan artefacts"),
    "approve_plan": TaskSpec("human", 60, "Show the reviewed plan to the user for approve / edit / reject",
                             requires=("review_plan",)),
    "schedule_sessions": TaskSpec("scheduler", 55, "Propose calendar times for the approved plan's coming sessions "
                                                   "(free slots around busy time; code, no LLM)"),
    "approve_calendar": TaskSpec("human", 54, "Show the proposed calendar changes for approve / edit / reject",
                                 requires=("schedule_sessions",)),
    "write_calendar": TaskSpec("scheduler", 53, "Write the approved changes to the calendar (retry, else .ics file)",
                               requires=("approve_calendar",)),
}

OPEN = {"pending", "in_progress", "waiting_human"}


def catalog_for_prompt() -> str:
    lines = []
    for name, spec in CATALOG.items():
        tag = "" if spec.available else "  [NOT AVAILABLE YET]"
        lines.append(f"- {name} (owner: {spec.owner}): {spec.description}{tag}")
    return "\n".join(lines)


@dataclass
class PatchResult:
    tasks: list[Task]
    added: list[Task] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)   # validator decisions, shown in the trace


def _new_id(tasks: list[Task], ttype: str) -> str:
    n = sum(1 for t in tasks if t.type == ttype) + 1
    return f"{ttype}#{n}"


def _latest(tasks: list[Task], ttype: str, statuses: set[str] | None = None) -> Task | None:
    for t in reversed(tasks):
        if t.type == ttype and t.status != "cancelled" and (statuses is None or t.status in statuses):
            return t
    return None


def _add(tasks: list[Task], ttype: str, reason: str, triggered_by: str, deps: list[str]) -> Task:
    spec = CATALOG[ttype]
    task = Task(id=_new_id(tasks, ttype), type=ttype, owner=spec.owner, priority=spec.priority,
                reason=reason, triggered_by=triggered_by, depends_on=list(dict.fromkeys(deps)))
    tasks.append(task)
    return task


def apply_patch(tasks: list[Task], patch: PlanPatch, triggered_by: str = "goal") -> PatchResult:
    """Validate a Planner patch and return the new task list. Never trusts the LLM's ordering."""
    tasks = [t.model_copy(deep=True) for t in tasks]
    res = PatchResult(tasks=tasks)

    # 1. cancellations: only open tasks can be cancelled
    for ttype in patch.cancel_types:
        for t in tasks:
            if t.type == ttype and t.status == "pending":
                t.status = "cancelled"
                res.notes.append(f"cancelled {t.id} (planner: no longer needed)")

    # 2. additions, in the order proposed; unknown / unavailable types are dropped
    for prop in patch.add:
        spec = CATALOG.get(prop.type)
        if spec is None:
            res.notes.append(f"rejected unknown task type '{prop.type}'")
            continue
        if not spec.available:
            res.notes.append(f"dropped {prop.type}: not available in this version")
            continue
        if prop.type == "screen_pain" and triggered_by != "event:pain_report":
            # R10 screens a pain report about an exercise in the plan; pain mentioned anywhere else (e.g. "my
            # shoulder hurts" at onboarding) is an injury, which Intake records and R4 handles (D63)
            res.notes.append("dropped screen_pain: there is no pain report to screen; an injury mentioned here is "
                             "recorded by Intake and handled by rule R4")
            continue
        if prop.type == "gather_requirements" and _latest(tasks, "gather_requirements", OPEN):
            res.notes.append("merged duplicate gather_requirements")
            continue
        deps = []
        for after in prop.after:
            dep = _latest(tasks, after)
            if dep is not None:
                deps.append(dep.id)
        res.added.append(_add(tasks, prop.type, prop.reason, triggered_by, deps))

    _enforce_invariants(res, triggered_by)
    _check_acyclic(res.tasks)
    return res


def _enforce_invariants(res: PatchResult, triggered_by: str) -> None:
    tasks = res.tasks
    # I0: a profile update in this patch runs first and is re-screened before anything else
    gather = next((t for t in res.added if t.type == "gather_requirements"), None)
    if gather is not None:
        screen = next((t for t in res.added if t.type == "screen_readiness"), None)
        if screen is None:
            screen = _add(tasks, "screen_readiness", "a changed profile must be re-screened", triggered_by,
                          [gather.id])
            res.added.insert(1, screen)
            res.notes.append(f"inserted {screen.id}: profile changes are re-screened (R1-R3)")
        for t in res.added:
            if t is not gather and gather.id not in t.depends_on:
                t.depends_on.append(gather.id)

    # I8: a weekly check-in is always reviewed against the logs first, and it can change the plan only through
    # the Analyst's adaptations (the policy table). On Groq the Planner sometimes proposed nothing ("a review
    # already happened") or a free revision straight from the user's note ("add more sets"), so the logs
    # were never read (D61). Free revisions stay with the approval gate, where the user edits a plan.
    if triggered_by == "event:weekly_checkin":
        for old in [t for t in res.added if t.type == "revise_program"]:
            tasks.remove(old)
            new = _add(tasks, "adapt_program", old.reason, triggered_by, old.depends_on)
            res.added[res.added.index(old)] = new
            res.notes.append(f"{old.id} -> {new.id}: a check-in changes the plan only through the Analyst's "
                             "adaptations")
        review = next((t for t in res.added if t.type == "weekly_review"), None)
        if review is None:
            review = _add(tasks, "weekly_review", "every check-in is read against the logs", triggered_by, [])
            res.added.insert(0, review)
            res.notes.append(f"inserted {review.id}: every check-in is reviewed against the logs")
        for t in res.added:
            if t is not review and review.id not in t.depends_on and t.type != "gather_requirements":
                t.depends_on.append(review.id)

    # I7: a calendar write needs the user's approval of *these* changes: every schedule_sessions,
    # approve_calendar and write_calendar in a patch get a fresh gate and write, never an old approval
    sched = next((t for t in res.added if t.type == "schedule_sessions"), None)
    if sched is None and any(t.type in {"approve_calendar", "write_calendar"} for t in res.added):
        sched = _add(tasks, "schedule_sessions", "calendar changes must be proposed before approval", triggered_by, [])
        res.added.insert(0, sched)
        res.notes.append(f"inserted {sched.id}: calendar changes are proposed first")
    if sched is not None:
        open_approval = _latest(tasks, "approve_plan", OPEN)
        if open_approval is not None and open_approval.id not in sched.depends_on:
            sched.depends_on.append(open_approval.id)     # schedule the plan the user approves, not a draft
        gate = next((t for t in res.added if t.type == "approve_calendar"), None)
        if gate is None:
            gate = _add(tasks, "approve_calendar", "the user approves calendar changes before any write",
                        triggered_by, [sched.id])
            res.added.append(gate)
            res.notes.append(f"inserted {gate.id}: calendar writes need the user's approval")
        write = next((t for t in res.added if t.type == "write_calendar"), None)
        if write is None:
            write = _add(tasks, "write_calendar", "write the approved calendar changes", triggered_by, [gate.id])
            res.added.append(write)
            res.notes.append(f"inserted {write.id}: runs only after {gate.id}")
        for a, b in ((gate, sched), (write, gate)):
            a.depends_on = [d for d in a.depends_on if not d.startswith(b.type)] + [b.id]

    for task in list(res.added):
        spec = CATALOG[task.type]
        # I1: required predecessor types must exist (insert them if missing) and be dependencies
        for req in spec.requires:
            dep = _latest(tasks, req)
            if dep is None:
                dep = _add(tasks, req, f"required before {task.type}", triggered_by, [])
                res.added.insert(0, dep)
                res.notes.append(f"inserted {dep.id}: required before {task.type}")
                # the inserted task may itself have requirements
                for req2 in CATALOG[req].requires:
                    dep2 = _latest(tasks, req2)
                    if dep2 is None:
                        dep2 = _add(tasks, req2, f"required before {req}", triggered_by, [])
                        res.notes.append(f"inserted {dep2.id}: required before {req}")
                    if dep2.id not in dep.depends_on:
                        dep.depends_on.append(dep2.id)
            if dep.id not in task.depends_on and dep.id != task.id:
                task.depends_on.append(dep.id)

    # I2: every new artefact-producing task is followed by a review that depends on it
    producers = [t for t in res.added if CATALOG[t.type].reviewed]
    if producers:
        review = next((t for t in res.added if t.type == "review_plan"), None)
        if review is None:
            review = _add(tasks, "review_plan", "every new plan version must pass the Safety Reviewer",
                          triggered_by, [])
            res.added.append(review)
            res.notes.append(f"inserted {review.id}: plans must be reviewed before anyone sees them")
        for p in producers:
            if p.id not in review.depends_on:
                review.depends_on.append(p.id)

    # I6: a pain report is screened (R10) before anything else in the same patch
    pain = next((t for t in res.added if t.type == "screen_pain"), None)
    if pain is not None:
        for t in res.added:
            if t is not pain and pain.id not in t.depends_on and t.type not in {"gather_requirements"}:
                t.depends_on.append(pain.id)

    # I4: nutrition waits for an open program task in the same plan, so it receives the training load
    program_task = next((t for t in reversed(res.added) if t.type in {"design_program", "revise_program"}), None)
    for t in res.added:
        if t.type in {"plan_nutrition", "revise_nutrition"} and program_task and program_task.id not in t.depends_on:
            t.depends_on.append(program_task.id)
            res.notes.append(f"{t.id} waits for {program_task.id} (needs the training load)")

    # I3: approval waits for the latest review; a new review needs a new approval
    review = _latest(tasks, "review_plan", OPEN)
    if review is not None:
        approval = _latest(tasks, "approve_plan", OPEN)
        if approval is None:
            approval = _add(tasks, "approve_plan", "the user approves every reviewed plan", triggered_by, [])
            res.added.append(approval)
            res.notes.append(f"inserted {approval.id}: human approval required after review")
        approval.depends_on = [d for d in approval.depends_on
                               if not d.startswith("review_plan")] + [review.id]

    # I5: no task depends on itself
    for t in tasks:
        t.depends_on = [d for d in t.depends_on if d != t.id]


def _check_acyclic(tasks: list[Task]) -> None:
    graph = {t.id: set(t.depends_on) for t in tasks}
    visiting, done = set(), set()

    def visit(node: str) -> None:
        if node in done:
            return
        if node in visiting:
            raise ValueError(f"task graph has a cycle at {node}")
        visiting.add(node)
        for dep in graph.get(node, ()):
            visit(dep)
        visiting.discard(node)
        done.add(node)

    for node in graph:
        visit(node)


def next_ready(tasks: list[Task]) -> Task | None:
    """Highest-priority pending task whose dependencies are all done (ties: oldest first)."""
    status = {t.id: t.status for t in tasks}
    ready = [t for t in tasks if t.status == "pending"
             and all(status.get(d) == "done" for d in t.depends_on)]
    if not ready:
        return None
    return max(ready, key=lambda t: (t.priority, -tasks.index(t)))


def blocked(tasks: list[Task]) -> list[Task]:
    """Pending tasks that can never run because a dependency failed or was cancelled."""
    status = {t.id: t.status for t in tasks}
    return [t for t in tasks if t.status == "pending"
            and any(status.get(d) in {"failed", "cancelled"} for d in t.depends_on)]


def default_onboarding_patch(goal: str) -> PlanPatch:
    """Fallback when the Planner LLM is unavailable (logged as degraded in the trace)."""
    from fitpilot.core.state import TaskProposal

    return PlanPatch(
        goal_summary=goal[:120],
        add=[TaskProposal(type="gather_requirements", reason="need a complete profile"),
             TaskProposal(type="screen_readiness", reason="safety screen before planning",
                          after=["gather_requirements"]),
             TaskProposal(type="design_program", reason="user wants a training plan", after=["screen_readiness"]),
             TaskProposal(type="review_plan", reason="safety review", after=["design_program"]),
             TaskProposal(type="approve_plan", reason="user approval", after=["review_plan"])],
        rationale="Default onboarding plan (planner LLM unavailable).")


NUTRITION_WORDS = ("diet", "meal", "food", "calorie", "kcal", "protein", "eat", "grocery", "breakfast", "lunch",
                   "dinner", "snack", "vegetarian", "vegan")


def default_feedback_patch(text: str, has_program: bool, has_nutrition: bool) -> PlanPatch:
    """Fallback when the Planner LLM is down and the user asked for changes: revise what they talked about."""
    from fitpilot.core.state import TaskProposal

    about_food = any(w in text.lower() for w in NUTRITION_WORDS)
    add = []
    if has_nutrition and about_food:
        add.append(TaskProposal(type="revise_nutrition", reason="user feedback about food (fallback routing)"))
    if has_program and (not about_food or not has_nutrition):
        add.append(TaskProposal(type="revise_program", reason="user feedback about training (fallback routing)"))
    return PlanPatch(goal_summary="", add=add,
                     rationale="Fallback plan (planner LLM unavailable): revise the plan the feedback is about.")


def set_status(tasks: list[Task], task_id: str, status: str, note: str = "") -> list[Task]:
    out = []
    for t in tasks:
        if t.id == task_id:
            t = t.model_copy(update={"status": status, "note": note or t.note})
        out.append(t)
    return out


def get(tasks: list[Task], task_id: str | None) -> Task | None:
    return next((t for t in tasks if t.id == task_id), None)
