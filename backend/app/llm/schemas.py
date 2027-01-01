from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class ToolChoice(BaseModel):
    model_config = ConfigDict(extra="ignore")

    tool_id: str
    reason: str = ""
    parameters: dict[str, Any] = Field(default_factory=dict)
    missing_parameters: list[str] = Field(default_factory=list)


class PlanStep(BaseModel):
    model_config = ConfigDict(extra="ignore")

    step: int = 1
    tool_id: str = ""
    depends_on: list[int] = Field(default_factory=list)
    parameters: dict[str, Any] = Field(default_factory=dict)
    missing_parameters: list[str] = Field(default_factory=list)
    output_ref: str = ""
    expected_output: str = ""
    notes: str = ""

    @field_validator("depends_on", mode="before")
    @classmethod
    def _deps(cls, value: object) -> list[int]:
        if value in (None, ""):
            return []
        if isinstance(value, int):
            return [value]
        if isinstance(value, list):
            out: list[int] = []
            for item in value:
                try:
                    out.append(int(item))
                except (TypeError, ValueError):
                    continue
            return out
        return []


class PlanResult(BaseModel):
    model_config = ConfigDict(extra="ignore")

    selected_tools: list[ToolChoice] = Field(default_factory=list)
    steps: list[PlanStep] = Field(default_factory=list)


class AdvisorDecision(BaseModel):
    model_config = ConfigDict(extra="ignore")

    mode: Literal["single", "plan", "clarify"] = "single"
    summary: str = ""
    clarification_question: str | None = None
    tool_ids: list[str] = Field(default_factory=list)
    steps: list[PlanStep] = Field(default_factory=list)
    parameters: dict[str, Any] = Field(default_factory=dict)

    @field_validator("tool_ids", mode="before")
    @classmethod
    def _ids(cls, value: object) -> list[str]:
        if isinstance(value, str) and value.strip():
            return [value.strip()]
        if isinstance(value, list):
            return [str(item) for item in value if str(item).strip()]
        return []

    @field_validator("mode", mode="before")
    @classmethod
    def _mode(cls, value: object) -> str:
        text = str(value or "single").strip().lower()
        if text in {"plan", "multi", "multi_step", "steps"}:
            return "plan"
        if text in {"clarify", "clarification", "ask"}:
            return "clarify"
        return "single"


AdvisorPick = AdvisorDecision
