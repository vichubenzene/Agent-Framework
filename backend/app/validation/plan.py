from __future__ import annotations

from app.llm.schemas import PlanResult
from app.registry.registry import ToolRegistry


def validate_plan(plan: PlanResult, registry: ToolRegistry) -> list[str]:
    errors: list[str] = []
    for choice in plan.selected_tools:
        if registry.get(choice.tool_id) is None:
            errors.append(f"Hallucinated tool_id rejected: {choice.tool_id}")
    steps = sorted(plan.steps, key=lambda s: s.step)
    graph: dict[int, list[int]] = {s.step: list(s.depends_on) for s in steps}
    if has_cycle(graph):
        errors.append("Circular step dependencies are not allowed")
    for step in steps:
        if registry.get(step.tool_id) is None:
            errors.append(f"Hallucinated tool_id in step {step.step}: {step.tool_id}")
        for dep in step.depends_on:
            if dep not in graph:
                errors.append(f"Step {step.step} depends on unknown step {dep}")
            if dep >= step.step:
                errors.append(f"Step {step.step} must depend only on earlier steps")
    return errors


def has_cycle(graph: dict[int, list[int]]) -> bool:
    visiting: set[int] = set()
    visited: set[int] = set()

    def dfs(node: int) -> bool:
        if node in visiting:
            return True
        if node in visited:
            return False
        visiting.add(node)
        for nxt in graph.get(node, []):
            if dfs(nxt):
                return True
        visiting.remove(node)
        visited.add(node)
        return False

    return any(dfs(n) for n in graph)
