from __future__ import annotations

from typing import Any

from app.llm.schemas import PlanResult, ToolChoice
from app.registry.models import ApiTool, ResponseExample
from app.registry.registry import ToolRegistry
from app.registry.text import html_to_plain
from app.validation.parameters import (
    PLACEHOLDER_HEADERS,
    build_curl,
    build_path,
    missing_required,
    nested_from_flat,
    validate_against_schema,
)


def materialize_recommendations(plan: PlanResult, registry: ToolRegistry, extra_params: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    extra_params = extra_params or {}
    recs = []
    for choice in plan.selected_tools:
        tool = registry.get(choice.tool_id)
        if tool:
            recs.append(build_recommendation(tool, choice, extra_params))
    if not recs:
        for step in plan.steps:
            tool = registry.get(step.tool_id)
            if tool:
                recs.append(
                    build_recommendation(
                        tool,
                        ToolChoice(tool_id=step.tool_id, reason=step.notes or f"Step {step.step}", parameters=step.parameters, missing_parameters=step.missing_parameters),
                        extra_params,
                    )
                )
    return recs


def materialize_steps(plan: PlanResult, registry: ToolRegistry, extra_params: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    extra_params = extra_params or {}
    out = []
    for step in sorted(plan.steps, key=lambda s: s.step):
        tool = registry.get(step.tool_id)
        if not tool:
            continue
        params = {**extra_params, **step.parameters}
        missing = missing_required(tool, params)
        ready = not missing and all(dep < step.step for dep in step.depends_on)
        out.append(
            {
                "step": step.step,
                "tool_id": tool.tool_id,
                "api_name": tool.name,
                "http_method": tool.http_method,
                "endpoint": tool.endpoint,
                "parameters": params,
                "depends_on": step.depends_on,
                "output_ref": step.output_ref or f"$steps.{step.step}.response",
                "expected_output": step.expected_output,
                "missing_parameters": missing,
                "ready": ready and not missing,
                "notes": (
                    "This step depends on a value returned by an earlier recommended call. "
                    "The value is a structured output reference, not an executed result."
                    if step.depends_on
                    else step.notes
                ),
            }
        )
    return out


def build_recommendation(tool: ApiTool, choice: ToolChoice, extra_params: dict[str, Any]) -> dict[str, Any]:
    params = {**extra_params, **choice.parameters}
    body = params.get("body") or nested_from_flat(params)
    missing = missing_required(tool, params)
    schema_errors = validate_against_schema(body, tool.request_body_schema, "body") if tool.request_body_schema and body else []
    expected = pick_expected_response(tool)
    path = build_path(tool.endpoint, params)
    unresolved = "{" in path and "}" in path
    return {
        "tool_id": tool.tool_id,
        "api_name": tool.name,
        "service": tool.service,
        "category": tool.category,
        "description": html_to_plain(tool.description),
        "http_method": tool.http_method,
        "endpoint": path if not unresolved else tool.endpoint,
        "raw_endpoint": tool.endpoint,
        "path_parameters": [p.model_dump() for p in tool.path_parameters],
        "query_parameters": [p.model_dump() for p in tool.query_parameters],
        "headers": PLACEHOLDER_HEADERS,
        "request_body": body or tool.example_request,
        "required_parameters": [p.name for p in tool.required_parameters()],
        "optional_parameters": [p.name for p in tool.optional_parameters()],
        "extracted_parameters": params,
        "missing_parameters": missing or choice.missing_parameters,
        "schema_errors": schema_errors,
        "example_curl": build_curl(tool, {**params, "body": body} if body else params),
        "expected_status_code": expected.status_code if expected else None,
        "expected_response_body": expected.body if expected else None,
        "response_source": expected.source if expected else "unknown",
        "response_note": expected_note(expected),
        "selection_explanation": choice.reason,
        "risk": tool.risk,
        "source_reference": tool.source_reference,
        "auth": "Authorization: Bearer YOUR_ACCESS_TOKEN",
        "execution": "not_executed",
    }


def pick_expected_response(tool: ApiTool) -> ResponseExample | None:
    documented = [r for r in tool.documented_responses if r.source == "documented" and r.status_code]
    success = [r for r in documented if r.status_code and 200 <= r.status_code < 300]
    if success:
        return success[0]
    if documented:
        return documented[0]
    if tool.request_body_schema:
        return ResponseExample(
            status_code=None,
            description="Illustrative placeholder generated from the request schema. Not a documented response.",
            body={"note": "illustrative_only"},
            source="illustrative",
        )
    return None


def expected_note(example: ResponseExample | None) -> str:
    if example is None:
        return "Expected response structure is unknown. No documented example or schema was available."
    if example.source == "documented":
        return "Documented example from the imported API specification. This is not a live API result."
    if example.source == "illustrative":
        return "Illustrative example derived from schema. Not a documented PayPal response and not executed."
    return "Expected response structure is unknown."
