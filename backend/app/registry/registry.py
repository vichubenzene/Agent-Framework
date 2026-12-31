from __future__ import annotations

from threading import RLock
from typing import Any, Literal

import yaml

from app.registry.internal_parser import parse_internal
from app.registry.models import ApiTool
from app.registry.openapi_parser import SpecParseError, parse_openapi
from app.registry.postman_parser import parse_postman

ImportFormat = Literal["auto", "postman", "openapi", "internal"]


class ToolRegistry:
    def __init__(self) -> None:
        self._lock = RLock()
        self._tools: dict[str, ApiTool] = {}

    def clear(self) -> None:
        with self._lock:
            self._tools.clear()

    def add_tools(self, tools: list[ApiTool]) -> int:
        with self._lock:
            for tool in tools:
                self._tools[tool.tool_id] = tool
            return len(tools)

    def get(self, tool_id: str) -> ApiTool | None:
        with self._lock:
            return self._tools.get(tool_id)

    def list_tools(self) -> list[ApiTool]:
        with self._lock:
            return list(self._tools.values())

    def count(self) -> int:
        with self._lock:
            return len(self._tools)

    def services(self) -> list[str]:
        return sorted({t.service for t in self.list_tools()})

    def categories(self) -> list[str]:
        return sorted({t.category for t in self.list_tools() if t.category})

    def import_bytes(self, payload: bytes, filename: str = "", fmt: ImportFormat = "auto") -> list[ApiTool]:
        text = payload.decode("utf-8-sig")
        detected = fmt if fmt != "auto" else detect_format(text, filename)
        if detected == "postman":
            import json

            try:
                document = json.loads(text)
            except json.JSONDecodeError as exc:
                raise SpecParseError(f"Invalid JSON: {exc}") from exc
            tools = parse_postman(document, source_reference=filename)
        elif detected == "internal":
            import json

            try:
                document = json.loads(text)
            except json.JSONDecodeError:
                document = yaml.safe_load(text)
            tools = parse_internal(document, source_reference=filename)
        else:
            document = yaml.safe_load(text)
            if not isinstance(document, dict):
                raise SpecParseError("OpenAPI document must be an object")
            tools = parse_openapi(document, source_reference=filename)
        self.add_tools(tools)
        return tools


def detect_format(text: str, filename: str = "") -> ImportFormat:
    lower = filename.lower()
    sample = text.lstrip()[:400].lower()
    if "postman" in lower or "schema.getpostman.com" in sample:
        return "postman"
    if '"tool_id"' in sample or sample.startswith('{"tools"') or '"tools":' in sample:
        return "internal"
    if "openapi" in sample or "swagger" in sample or lower.endswith((".yaml", ".yml")):
        return "openapi"
    if sample.startswith("{"):
        if '"item"' in sample and '"info"' in sample:
            return "postman"
        return "openapi"
    return "openapi"
