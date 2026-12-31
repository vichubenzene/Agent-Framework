from __future__ import annotations

from threading import RLock

import yaml

from app.registry.models import ApiTool
from app.registry.general_parser import SpecParseError, parse_spec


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

    def import_bytes(self, payload: bytes, filename: str = "") -> list[ApiTool]:
        text = payload.decode("utf-8-sig")
        document = yaml.safe_load(text)
        if not isinstance(document, dict):
            raise SpecParseError("API spec must be an object")
        tools = parse_spec(document, source_reference=filename)
        self.add_tools(tools)
        return tools
