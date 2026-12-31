from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator


class ToolChoice(BaseModel):
    model_config = ConfigDict(extra="ignore")

    tool_id: str
    reason: str = ""
    parameters: dict[str, Any] = Field(default_factory=dict)
    missing_parameters: list[str] = Field(default_factory=list)


class PlanResult(BaseModel):
    model_config = ConfigDict(extra="ignore")

    selected_tools: list[ToolChoice] = Field(default_factory=list)
    steps: list[dict[str, Any]] = Field(default_factory=list)


class AdvisorPick(BaseModel):
    model_config = ConfigDict(extra="ignore")

    tool_ids: list[str] = Field(default_factory=list)
    summary: str = ""

    @field_validator("tool_ids", mode="before")
    @classmethod
    def _ids(cls, value: object) -> list[str]:
        if isinstance(value, str) and value.strip():
            return [value.strip()]
        if isinstance(value, list):
            return [str(item) for item in value if str(item).strip()]
        return []
