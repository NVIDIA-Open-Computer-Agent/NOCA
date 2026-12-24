# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Typed planning proposals; activation and task lifecycle belong to the orchestrator."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, replace
import json
import mimetypes
from pathlib import Path
import re
from graphlib import CycleError, TopologicalSorter
from typing import Annotated, Callable, Literal

from openai import APITimeoutError
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator
from pydantic_ai import Agent, BinaryContent, ToolOutput, UsageLimits
from pydantic_ai.exceptions import ModelHTTPError, ModelRetry, UnexpectedModelBehavior, UsageLimitExceeded
from pydantic_ai.models import Model

from .audit import AuditHooks, ModelRetryPolicy
from .config import ConfigurationError, Settings
from .mcp import server_summary
from .executor import Profile, configured_model, output_truncated
from .skill_library import MAX_ASSIGNED, check_assignment, load_library

Identifier = Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")]
Nonblank = Annotated[str, Field(min_length=1, pattern=r"\S")]


class PlanStep(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: Identifier
    # A reused step is a reference; the orchestrator restores its recorded definition.
    description: Nonblank | None = None
    profile: Profile | None = None
    dependencies: list[Identifier] = Field(default_factory=list)
    reuse: bool = False
    skills: list[Identifier] = Field(default_factory=list)

    @model_validator(mode="after")
    def known_skills(self) -> PlanStep:
        # A reused step keeps its recorded skills; the orchestrator restores them.
        if not self.reuse:
            check_assignment(self.skills, self.profile)
        return self

    @model_validator(mode="after")
    def defined_unless_reused(self) -> PlanStep:
        if not self.reuse and (self.description is None or self.profile is None):
            raise ValueError("New steps need a description and profile; only reuse=true steps may omit them")
        return self


class Plan(BaseModel):
    model_config = ConfigDict(extra="forbid")

    steps: list[PlanStep] = Field(min_length=1)
    requirements: list[Nonblank] = Field(default_factory=list)

    @model_validator(mode="after")
    def valid_graph(self) -> Plan:
        ids = {step.id for step in self.steps}
        if len(ids) != len(self.steps):
            raise ValueError("Step IDs must be unique")
        for step in self.steps:
            if len(set(step.dependencies)) != len(step.dependencies):
                raise ValueError("Dependencies must be unique")
            if step.id in step.dependencies or not set(step.dependencies) <= ids:
                raise ValueError("Dependencies must reference other steps in the plan")
        try:
            TopologicalSorter({s.id: s.dependencies for s in self.steps}).prepare()
        except CycleError:
            raise ValueError("Plan dependencies must not contain cycles") from None
        return self


@dataclass
class PlanningResult:
    output: Plan | Assessment | Clarification | None
    error: str | None
    model_requests: int


class Clarification(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: Nonblank


class Evidence(BaseModel):
    model_config = ConfigDict(extra="forbid")
    step_id: Identifier
    observation_id: Nonblank


class RequirementOutcome(BaseModel):
    model_config = ConfigDict(extra="forbid")
    requirement_id: Identifier
    requirement: str | None = None
    status: Literal["satisfied", "unmet", "unknown"]
    reason: Nonblank
    evidence: list[Evidence] = Field(default_factory=list)


class Assessment(BaseModel):
    model_config = ConfigDict(extra="forbid")
    conclusion: Nonblank
    requirements: list[RequirementOutcome] = Field(min_length=1)


_LEAKED_PARAMETER = re.compile(r'\s*<parameter name="([^"]+)">')
_POSITION = re.compile(r"\$?(\d+)")


def _leaked_value(field: str, text: str):
    """Parse one leaked fragment: a JSON list or step object, or a requirement string."""
    text = text.strip().removesuffix("</parameter>").strip()
    if field == "steps" or text[:1] in "[{":
        return json.loads(text)
    return text


def repair_plan_arguments(args):
    """Rebuild propose_plan arguments when the model leaked tool-call markup into them.

    Observed forms: a whole field leaked into another (requirements holding
    '<parameter name="steps">[...]'), and lists split positionally ('<parameter
    name="$0">...' with later items under "$1", "2"...). Returns repaired arguments
    and the fields whose content was lost, or None when the structure cannot be
    recovered unambiguously; normal validation and model correction then apply.
    """
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except ValueError:
            return None
    if not isinstance(args, dict) or not any(
            (isinstance(v, str) and "<parameter name=" in v) or _POSITION.fullmatch(k)
            for k, v in args.items()):
        return None
    fields, lost, positional, repaired = {}, [], {}, False
    try:
        for key, value in args.items():
            if match := _POSITION.fullmatch(key):
                positional[int(match.group(1))] = value
                repaired = True
                continue
            if key not in ("steps", "requirements"):
                return None  # Nested fields were flattened; their grouping is lost.
            leaked = _LEAKED_PARAMETER.match(value) if isinstance(value, str) else None
            if leaked is None:
                name, item = key, value
            else:
                name, rest = leaked.group(1), value[leaked.end():]
                if "<parameter name=" in rest:
                    return None
                if name in ("steps", "requirements"):
                    item = _leaked_value(name, rest)
                    if name != key:
                        lost.append(key)  # The host field's own content was replaced.
                elif _POSITION.fullmatch(name) and int(_POSITION.fullmatch(name).group(1)) == 0:
                    name, item = key, [_leaked_value(key, rest)]
                else:
                    return None
                repaired = True
            if name in fields:
                return None  # Two candidates for one field; argument order must not choose.
            fields[name] = item
        for index in sorted(positional):
            item = positional[index]
            if isinstance(item, str) and item.strip()[:1] == "{":
                item = json.loads(item)
            target = "steps" if isinstance(item, dict) else "requirements"
            if not isinstance(fields.get(target), list) or len(fields[target]) != index:
                return None  # Positions must continue a list started at item 0.
            fields[target].append(item)
    except ValueError:
        return None
    if not repaired or set(lost) & set(fields):
        return None
    return fields, sorted(set(lost) - set(fields))


def _constrained_plan_schema(schema: dict, settings: Settings, replacement: bool) -> dict:
    """Narrow the advertised proposal. Plan and the orchestrator still validate every reply."""
    schema = deepcopy(schema)
    steps = schema["properties"]["steps"]
    steps["maxItems"] = settings.limits.max_steps
    if settings.compatibility_for("planner").verify_in_place:
        steps["description"] = (
            "One step per distinct goal. For a single desktop operation, return exactly one step "
            "covering observation, action and verification together."
        )
    step = schema["$defs"]["PlanStep"]
    fields = step["properties"]
    for name in ("description", "profile"):
        fields[name], = (option for option in fields[name]["anyOf"] if option["type"] != "null")
        step["required"].append(name)
    fields.pop("reuse")
    names = sorted(load_library()) if settings.skills.enabled else []
    if names:
        fields["skills"].update(maxItems=MAX_ASSIGNED, uniqueItems=True)
        fields["skills"]["items"]["enum"] = names
    else:
        fields.pop("skills")
    if replacement:
        # Reused steps are references. Only the orchestrator knows which results are eligible.
        reference = {
            "type": "object", "additionalProperties": False, "required": ["id", "reuse"],
            "properties": {"id": fields["id"], "dependencies": fields["dependencies"],
                           "reuse": {"type": "boolean", "const": True}},
        }
        steps["items"] = {"anyOf": [steps["items"], reference]}
    return schema


class _PlanningRequests(AuditHooks):
    def __init__(self, limit: int | None, on_request=None, audit=None, retry=None, *, settings, context):
        super().__init__(audit, retry=retry)
        compatibility = settings.compatibility_for("planner")
        self.compatibility = compatibility
        self.repair_json_arguments = compatibility.repair_json_arguments
        self.plan_settings = settings if compatibility.constrained_planner_schema else None
        self.replacement = context.get("plan") is not None
        self.limit = limit
        self.requests = 0
        self.on_request = on_request
        self.rejection = None

    async def prepare_output_tools(self, ctx, tool_defs):
        if self.plan_settings is None:
            return tool_defs
        return [replace(tool, parameters_json_schema=_constrained_plan_schema(
                    tool.parameters_json_schema, self.plan_settings, self.replacement))
                if tool.name == "propose_plan" else tool for tool in tool_defs]

    def reserve_retry(self):
        # Count attempted requests too, including provider failures and retries.
        if self.limit is not None and self.requests >= self.limit:
            raise UsageLimitExceeded("Planning allocation exhausted")
        if self.on_request is not None:
            self.on_request()
        self.requests += 1

    async def before_model_request(self, ctx, request_context):
        self.reserve_retry()
        self.rejection = None
        return await super().before_model_request(ctx, request_context)

    async def before_output_validate(self, ctx, *, output_context, output):
        self.rejection = None
        call = output_context.tool_call
        if call is not None and call.tool_name == "propose_plan":
            repaired = repair_plan_arguments(output)
            if repaired is not None:
                output, lost = repaired
                # Record the repair without free-form plan content.
                steps = output.get("steps")
                self.emit("plan_arguments_repaired", lost_fields=lost,
                          steps=len(steps) if isinstance(steps, list) else None)
        if self.repair_json_arguments and call is not None:
            return self.repair_arguments(output, output_context.tool_def, "plan_arguments_repaired")
        return output

    async def on_output_validate_error(self, ctx, *, output_context, output, error):
        self.emit("planning_validation_error", error=type(error).__name__)
        if isinstance(error, ValidationError):
            issues = error.errors(include_input=False, include_url=False)
            # Keep the SDK's detailed feedback for graph/constraint failures.
            if any(e["type"] not in {"list_type", "extra_forbidden", "missing"} for e in issues):
                raise error
            details = "; ".join(f"{'.'.join(map(str, e['loc'])) or 'output'}: {e['type']}"
                                for e in issues[:8])
            raise ModelRetry(
                "Return corrected tool arguments matching the JSON schema. List fields must be JSON arrays, "
                "not strings or XML parameter fragments; omit unexpected fields. " + details
            ) from None
        raise error


INSTRUCTIONS = """Plan the user's full objective and constraints as executable steps.
Choose the smallest sufficient plan that covers the full request. Group related
interactions into steps with meaningful outcomes; let the executor choose the
navigation, selections and tool calls. Do not create separate steps for each UI
action. Describe the evidence needed to finish each outcome, using checks within
the execution step when practical rather than duplicating them in extra steps.
Keep requirements grounded in the user's request and explicit updates. Do not add
paraphrases, optional improvements, speculative cleanup or implementation choices
as new requirements. Treat interpretations of ambiguous targets as assumptions:
use the user's intent and observed structure to resolve them before making changes,
and ask for clarification when a material ambiguity cannot be resolved.
Expand the plan only for a relevant gap supported by observations. Preserve unrelated
state and avoid broad changes when a targeted action meets the request. Existing
valid evidence is sufficient unless subsequent actions or contradictory observations
call it into question; do not require exhaustive checks of unrelated state.
Respect the supplied execution_environment capabilities and restrictions, but do not
turn its tool instructions into additional user objectives or deliverables.
Use only computer_use, browser_use and terminal_use. Browser use has browser tools
only; assign commands and file work to terminal_use. Its task_command tool runs
Bash/Python in the existing agent sandbox without needing a target terminal service;
reads and metadata changes follow OS permissions; content writes are limited to
its task directory, /dev/null and /dev/shm;
use it for local computation and artifact preparation. The terminal tool operates
on the remote target. Use computer_use
for desktop actions. Include verification of requested outcomes using those same
profiles. Prefer verification that preserves the requested end state. If checking
an outcome can change it, include a subsequent check and any necessary restoration
within the user's authorized scope. Do not add unrelated changes as verification.
A completed plan is not proof that the user's objective is satisfied.
Each execution step must gather its own observations to support its outcome;
prior results provide context, but their observation IDs cannot be cited as that
step's own evidence. The orchestrator assembles the final conclusion and evidence
across steps. Do not add a reporting-only step unless the user requests a separate
deliverable, such as writing or sending a report.
Preserve real dependencies, including references to steps listed later. Leave
independent work independent; the orchestrator enforces the user's execution mode
and shared-target conflicts. Do not invent additional user requirements or weaken
the requested objective. Return a proposal only; you cannot execute tools, grant
approvals, mark steps completed or activate the plan.
For recovery_reviewed_steps, human context is not a successful execution result.
Keep confirmed reusable work and plan fresh verification of interrupted outcomes.
On replacement plans, retain completed steps with reuse=true when their evidence
is needed to establish any part of the full objective, including earlier source
collection and constraints. Final assessment can cite only steps in the current
plan; dropping completed steps also removes their evidence from eligibility.
For every new execution, choose an ID absent from all prior results, not merely
absent from the previous plan. Do not paraphrase existing requirements into new
requirements on every replan; add only genuinely new user constraints.
Do not repeat an action because its result was lost. If its effect is still unknown,
request clarification; new action approvals are enforced by the orchestrator.
When context lists skills, give each step the skills (at most 3) whose description
matches that step's work and whose profiles include the step's profile; leave skills
empty when none fits. Assigned skills are given to the step's executor in full.
Follow a planning skill's planning_notes when choosing how to split work. Skills are
know-how, not requirements: do not add steps or requirements because a skill exists.
"""


PLAN_CORRECTIONS = {
    "invalid_result_reuse": "reuse=true is only for steps that completed with evidence; give any other work a new id.",
    "step_id_already_attempted": "that id already ran; give new work a new id, or set reuse=true for a completed step.",
    "unchanged_failed_plan": "it repeats a failed step unchanged; change the approach using the failure, or ask a question.",
    "unchanged_plan": "every step is reused, so it adds no work; add steps for the unmet requirements, or ask a question.",
}


async def create_plan(
    query: str,
    *,
    settings: Settings,
    request_budget: int | None,
    model: Model | None = None,
    context: dict | None = None,
    review: Callable[[Plan], str | None] | None = None,
    on_request=None, audit=None,
) -> PlanningResult:
    """Generate a proposal; the optional request callback persists usage only.

    The caller allocates from the remaining task budget and persists the returned
    request count even when planning fails. Each output tool permits two validation
    corrections, including rejections from `review`, which returns a reason code;
    transient provider failures are retried within the configured model retry
    policy. All attempts respect the request budget, and no fallback plan is accepted.
    """
    instructions = INSTRUCTIONS + (
        "\nFor replacements, retain all user requirements. To reuse a completed step, give its id with "
        "reuse=true; its recorded description, profile and skills are kept. Use new IDs for changed work. "
        "Never repeat the same failed action without an actionable correction. Ask a concrete question "
        "when information is missing."
    )
    if settings.compatibility_for("planner").verify_in_place:
        instructions += (
            "\nFor a single desktop change, use one computer_use step. Include initial observation, "
            "the action and its immediate verification in that step. Do not split them into separate "
            "steps. Preserve distinct goals and dependencies. On recovery, check what already happened "
            "before proposing another change."
        )
    return await _propose(
        query, settings=settings, request_budget=request_budget, model=model,
        output_types=[ToolOutput(Plan, name="propose_plan"), ToolOutput(Clarification, name="clarify")],
        instructions=instructions,
        context=context or {}, review=review, on_request=on_request, audit=audit,
    )


async def assess_task(query: str, *, settings: Settings, request_budget: int | None,
                      context: dict, model: Model | None = None, on_request=None, audit=None,
                      images=()) -> PlanningResult:
    """images: (label, path, media_type) evidence, or legacy (label, path) pairs."""
    return await _propose(
        query, settings=settings, request_budget=request_budget, model=model,
        output_types=[ToolOutput(Assessment, name="assess"), ToolOutput(Clarification, name="clarify")],
        instructions="""Assess the original user objective, every constraint and later update
against the supplied results. Do not equate finished steps with task success.
Check that the chosen targets and changes match the original request, not merely
the plan's interpretation. A step's conclusion is a claim to assess against its
evidence, not an additional user requirement. Require further work only for a
specific unmet or uncertain user outcome; optional improvements and unrelated
state are not completion blockers.
Execution environment instructions constrain how work is performed; they are not
additional user deliverables. Evaluate evidence in the context of subsequent
actions and outcomes. An earlier observation cannot establish a final-state
requirement if later actions invalidated it. Require supporting evidence after
those changes, or report unmet/unknown so the orchestrator can address the gap.
Do not discard earlier evidence merely because newer observations exist: retain
it when subsequent actions do not affect the condition it establishes.
A mismatch that a step itself reports between its result and the requested
content (for example text changed by autocorrect, a skipped item, or a stated
deviation) leaves that requirement unmet unless later evidence shows it was
corrected.
skill_checks, when present, list for each step how its kind of work is normally
confirmed. Use them to judge whether the evidence really establishes the requested
details (exact values, locations, names, formats); when a relevant check has no
supporting evidence or the evidence contradicts the request, report that requirement
unknown or unmet. They are not additional requirements: skip checks the request makes
irrelevant, and never require changing content the request did not ask to change.
Return exactly one outcome for each supplied requirement_id (r1, r2, etc.). Use
the supplied ID without rewriting it; the orchestrator fills in requirement text.
Cite only step IDs present in the current plan, including explicitly reused steps.
Other historical results provide context but are not eligible completion evidence.
If context includes assessment_feedback, your previous assessment was rejected for
the listed completion_gaps. For missing_evidence_requirements, review the existing
observations and supply supporting references, or report unknown/unmet if unsupported.
Return one outcome per listed requirement_id and cite
only observation IDs listed under eligible_evidence for their step. When no eligible
observation supports a requirement, report it unknown or unmet; do not repeat a
rejected citation or lower the evidence standard.
Cite step_id and observation_id from the evidence. Copy observation_id exactly
from observations[].id; screenshot IDs and artifact filenames are not observation
IDs. Report unmet or unknown when unsupported; never
invent evidence. Identify missing work even when the generated plan omitted it.
Every satisfied requirement needs a nonempty evidence list, including requirements
derived from human responses. Cite the subsequent observation showing the supplied
answer was applied, alongside the recorded response context. A satisfied outcome
with no observation references will be rejected; do not omit them even when the
answer is already present in task context. Report unknown if evidence is insufficient.
Profile identity names an execution capability, not an individual tool: for example,
inspect_image used within computer_use remains computer_use work. Agent-side
evidence artifacts and target files are different locations; assess write constraints
against their stated scope. Do not invent stronger constraints than the user's.
Observation arguments retain action names but redact free-form values. Do not infer
commands, paths or input content from redacted fields. Assess constraints using
returned evidence and supported step outcomes; report unknown when those are
insufficient. For constraints on the agent's actions, use the executor's explicit
account of performed actions together with the corresponding observations. Do not
demand a global filesystem audit to establish the scope of those actions unless
the user requested one. An omitted scope claim is not evidence that a constraint
was satisfied. Arguments alone do not prove an action succeeded.
Your conclusion becomes the task's final report when the orchestrator accepts it.
Include the requested findings, paths and supporting results there. Do not require
a pre-existing reporting step or separate final message; require a separate report
artifact or delivery only when the user explicitly requested that deliverable.
Evidence screenshots may be attached, each labelled step_id/observation_id. Examine
them yourself rather than relying on step conclusions. Check the result against the
original request's literal wording, not the plan's interpretation: the changed item
is the one the user described; every item in the result meets the request's
condition; and nothing that should have stayed as it was was changed. A requirement
that fails any of these checks is unmet; cite the observation that shows it.
You cannot execute tools or declare the task successful. Ask a concrete question
only when an answer is needed to resolve ambiguity.""",
        context=context, on_request=on_request, audit=audit, images=images,
    )


def _prompt(query, context, images=()):
    """The JSON request, followed by labelled images with their saved media types."""
    text = json.dumps({"query": query, "context": context})
    attached = []
    for label, path, *media_types in images:
        # Accept the older (label, path) form for callers retaining PNG evidence.
        media_type = media_types[0] if media_types else mimetypes.guess_type(path)[0]
        if media_type is None or not media_type.startswith("image/"):
            continue
        try:
            data = Path(path).read_bytes()
        except OSError:
            continue  # A missing artifact is reported elsewhere; never block assessment.
        attached += [f"Evidence screenshot {label}:", BinaryContent(data=data, media_type=media_type)]
    return [text, *attached] if attached else text


PLANNER_TRUNCATION_NOTE = (
    "\nYour previous answer was cut off at the output token limit. Answer concisely: keep step "
    "instructions short and do not restate the request.")
# Adaptive thinking does not see max_tokens: at max effort a call can spend the whole output limit
# reasoning and return nothing, and repeating it at the same effort often does the same. After such
# a cut-off, retry at these lower efforts in turn; other efforts retry once unchanged.
TRUNCATION_RETRY_EFFORTS = {"max": ("xhigh", "high"), "xhigh": ("high",)}


async def _propose(query, *, settings, request_budget, model, output_types, instructions, context, review=None,
                   on_request=None, audit=None, images=()):
    if not query.strip() or (request_budget is not None and (type(request_budget) is not int or request_budget < 0)):
        raise ValueError("A nonblank query and nonnegative integer budget or None are required")
    limit = min((n for n in (request_budget, settings.limits.max_model_requests) if n is not None), default=None)
    if limit == 0:
        return PlanningResult(None, "model_request_budget_exhausted", 0)
    hooks = _PlanningRequests(limit, on_request, audit, ModelRetryPolicy.from_limits(settings.limits),
                              settings=settings, context=context)

    async def run(selected: Model, note: str = "", effort: str | None = None) -> PlanningResult:
        agent = Agent(
            selected,
            instructions=(instructions + f"\nUse at most {settings.limits.max_steps} steps." + server_summary(settings)
                          + note),
            output_type=output_types,
            # Let the model correct typed output; never retry execution tools.
            retries={"output": 2, "tools": 0},
            capabilities=[hooks],
        )
        if review is not None:
            @agent.output_validator
            def reviewed(output):
                if isinstance(output, Plan) and (reason := review(output)):
                    hooks.rejection = reason
                    raise ModelRetry(f"Plan rejected ({reason}): {PLAN_CORRECTIONS.get(reason, 'revise the plan.')}")
                return output
        result = await agent.run(_prompt(query, context, images), usage_limits=UsageLimits(request_limit=limit),
                                 model_settings={"openai_reasoning_effort": effort} if effort else None)
        if isinstance(result.output, Plan) and len(result.output.steps) > settings.limits.max_steps:
            return PlanningResult(None, "plan_step_limit_exceeded", hooks.requests)
        return PlanningResult(result.output, None, hooks.requests)

    async def run_recovering_truncation(selected: Model) -> PlanningResult:
        # A plan cut off at the output limit (often while reasoning) is retried, asking for brevity
        # and at a lower effort where one is configured, before it counts as an invalid plan.
        try:
            return await run(selected)
        except UnexpectedModelBehavior as exc:
            if hooks.rejection or not output_truncated(exc):
                raise
        try:
            configured = settings.model_for("planner").reasoning_effort
        except ConfigurationError:  # An injected model needs no configured planner role.
            configured = None
        efforts = TRUNCATION_RETRY_EFFORTS.get(configured or "", (None,))
        for index, effort in enumerate(efforts):
            hooks.emit("planning_truncated_retry", **({"effort": effort} if effort else {}))
            try:
                return await run(selected, PLANNER_TRUNCATION_NOTE, effort)
            except ModelHTTPError as exc:
                # A model may not offer every effort level (for example max but no xhigh) and rejects
                # the request: try the next lower level, and after the last one retry at the
                # configured effort with only the brevity note.
                if effort is None or exc.status_code not in (400, 422):
                    raise
                hooks.emit("planning_effort_unsupported", effort=effort, status=exc.status_code)
                if index == len(efforts) - 1:
                    return await run(selected, PLANNER_TRUNCATION_NOTE)
            except UnexpectedModelBehavior as exc:
                if hooks.rejection or not output_truncated(exc) or index == len(efforts) - 1:
                    raise

    try:
        if model is not None:
            return await run_recovering_truncation(model)
        async with configured_model(
            settings.model_for("planner"), settings.limits.request_timeout_seconds
        ) as selected:
            return await run_recovering_truncation(selected)
    except UsageLimitExceeded:
        error = "model_request_budget_exhausted"
    except UnexpectedModelBehavior:
        error = hooks.rejection or "invalid_plan"
    except (APITimeoutError, TimeoutError):
        error = "model_timeout"
    except ModelHTTPError as exc:
        error = f"model_http_{exc.status_code}"
    except Exception:
        # Provider messages and rejected output can contain sensitive data.
        error = "planning_error"
    hooks.emit("planning_failed", error=error)
    return PlanningResult(None, error, hooks.requests)
