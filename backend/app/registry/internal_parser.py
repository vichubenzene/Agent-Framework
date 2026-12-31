from __future__ import annotations

from typing import Any

from app.registry.models import ApiTool
from app.registry.openapi_parser import SpecParseError


def parse_internal(document: dict[str, Any] | list[Any], source_reference: str = "") -> list[ApiTool]:
    if isinstance(document, dict) and "tools" in document:
        items = document["tools"]
    elif isinstance(document, list):
        items = document
    elif isinstance(document, dict) and "tool_id" in document:
        items = [document]
    else:
        raise SpecParseError("Internal tool format must be a tool object, list, or {tools: [...]}")
    tools: list[ApiTool] = []
    for item in items:
        if not isinstance(item, dict):
            raise SpecParseError("Each internal tool must be an object")
        if source_reference and not item.get("source_reference"):
            item = {**item, "source_reference": source_reference, "source_type": item.get("source_type") or "internal"}
        tools.append(ApiTool.model_validate(item))
    return tools
