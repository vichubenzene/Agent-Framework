from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

RiskLevel = Literal["read", "write", "destructive", "unknown"]
SchemaOrigin = Literal["documented", "inferred_from_example", "unknown"]


class ParameterSpec(BaseModel):
    name: str
    location: Literal["path", "query", "header", "cookie", "body"]
    required: bool = False
    description: str = ""
    value_schema: dict[str, Any] = Field(default_factory=dict)
    example: Any = None
    origin: SchemaOrigin = "documented"


class ResponseExample(BaseModel):
    status_code: int | None = None
    description: str = ""
    body: Any = None
    source: Literal["documented", "illustrative", "unknown"] = "documented"


class ApiTool(BaseModel):
    tool_id: str
    name: str
    service: str
    category: str = ""
    description: str = ""
    http_method: str
    endpoint: str
    base_url: str = "https://api-m.sandbox.paypal.com"
    path_parameters: list[ParameterSpec] = Field(default_factory=list)
    query_parameters: list[ParameterSpec] = Field(default_factory=list)
    header_parameters: list[ParameterSpec] = Field(default_factory=list)
    body_parameters: list[ParameterSpec] = Field(default_factory=list)
    request_body_schema: dict[str, Any] | None = None
    request_body_origin: SchemaOrigin = "unknown"
    example_request: Any = None
    documented_responses: list[ResponseExample] = Field(default_factory=list)
    auth_required: bool = True
    auth_type: str = "bearer"
    aliases: list[str] = Field(default_factory=list)
    example_queries: list[str] = Field(default_factory=list)
    risk: RiskLevel = "unknown"
    source_type: str = "openapi"
    source_reference: str = ""
    tags: list[str] = Field(default_factory=list)

    def searchable_text(self) -> str:
        parts = [
            self.tool_id,
            self.name,
            self.service,
            self.category,
            self.description,
            self.http_method,
            self.endpoint,
            " ".join(self.aliases),
            " ".join(self.tags),
            " ".join(self.example_queries),
        ]
        for param in self.all_parameters():
            parts.append(f"{param.name} {param.description}")
        return " ".join(p for p in parts if p)

    def all_parameters(self) -> list[ParameterSpec]:
        return (
            self.path_parameters
            + self.query_parameters
            + self.header_parameters
            + self.body_parameters
        )

    def required_parameters(self) -> list[ParameterSpec]:
        return [p for p in self.all_parameters() if p.required]

    def optional_parameters(self) -> list[ParameterSpec]:
        return [p for p in self.all_parameters() if not p.required]

    def compact_schema(self) -> dict[str, Any]:
        return {
            "tool_id": self.tool_id,
            "name": self.name,
            "service": self.service,
            "category": self.category,
            "description": self.description[:800],
            "http_method": self.http_method,
            "endpoint": self.endpoint,
            "risk": self.risk,
            "auth_required": self.auth_required,
            "required_parameters": [
                {
                    "name": p.name,
                    "location": p.location,
                    "description": p.description[:240],
                    "schema": _trim_schema(p.value_schema),
                }
                for p in self.required_parameters()
            ],
            "optional_parameters": [
                {
                    "name": p.name,
                    "location": p.location,
                    "description": p.description[:160],
                    "schema": _trim_schema(p.value_schema),
                }
                for p in self.optional_parameters()[:12]
            ],
            "request_body_schema": _trim_schema(self.request_body_schema),
            "documented_status_codes": [
                r.status_code for r in self.documented_responses if r.status_code
            ],
        }


def _trim_schema(schema: dict[str, Any] | None, depth: int = 0) -> dict[str, Any] | None:
    if not schema or depth > 4:
        return schema if schema else None
    if not isinstance(schema, dict):
        return None
    out: dict[str, Any] = {}
    for key in ("type", "format", "enum", "required", "nullable", "minimum", "maximum", "description"):
        if key in schema:
            out[key] = schema[key]
    if "properties" in schema and isinstance(schema["properties"], dict):
        out["properties"] = {
            name: _trim_schema(prop, depth + 1) if isinstance(prop, dict) else prop
            for name, prop in list(schema["properties"].items())[:20]
        }
    if "items" in schema and isinstance(schema["items"], dict):
        out["items"] = _trim_schema(schema["items"], depth + 1)
    return out
