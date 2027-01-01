from __future__ import annotations

import re
from typing import Any

from app.registry.models import ApiTool
from app.sessions.models import ChatSession

_ACTIONS = (
    "create",
    "send",
    "list",
    "search",
    "get",
    "update",
    "delete",
    "capture",
    "refund",
    "authorize",
    "void",
    "cancel",
)

_SYSTEM_HINTS = (
    "system_search",
    "how many tools",
    "how many api",
    "how many registered",
    "registered tool",
    "registered api",
    "session status",
    "what model",
    "which model",
    "what tools",
    "which tools",
    "tools are available",
    "apis are available",
    "what services",
    "which services",
    "what categories",
    "which categories",
    "system status",
    "what happened",
    "previous request",
    "last request",
    "last recommendation",
    "show traces",
    "request history",
)

_KNOWLEDGE_HINTS = (
    "how does",
    "how do they",
    "what is the difference",
    "what's the difference",
    "explain ",
    "prereq",
    "documentation",
    "what are the requirements",
    "what is invoicing",
    "how does invoice",
)

_FOLLOW_HINTS = (
    "change",
    "instead",
    "also",
    "same",
    "that amount",
    "the amount",
    "make it",
    "update it",
    "now send",
    "then send",
    "use that",
)

_AMOUNT = re.compile(r"\$\s*(\d+(?:\.\d{1,2})?)|\b(\d+(?:\.\d{1,2})?)\s*(usd|dollars?)\b", re.I)
_EMAIL = re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.I)


def classify_route(text: str) -> str:
    q = (text or "").lower()
    if any(hint in q for hint in _SYSTEM_HINTS):
        return "system"
    if any(hint in q for hint in ("how do i ", "how can i ", "how to ")):
        return "recommend"
    if any(hint in q for hint in _KNOWLEDGE_HINTS):
        return "knowledge"
    return "recommend"


def extract_parameters(text: str, prior: dict[str, Any] | None = None) -> dict[str, Any]:
    params = dict(prior or {})
    match = _AMOUNT.search(text or "")
    if match:
        amount = match.group(1) or match.group(2)
        params["amount"] = amount
        params["currency"] = "USD"
        params.setdefault("body", {})
        if isinstance(params["body"], dict):
            params["body"].setdefault("amount", {})
            if isinstance(params["body"]["amount"], dict):
                params["body"]["amount"]["value"] = amount
                params["body"]["amount"]["currency"] = "USD"
    email = _EMAIL.search(text or "")
    if email:
        params["email"] = email.group(0)
        params.setdefault("body", {})
        if isinstance(params["body"], dict):
            params["body"]["email"] = email.group(0)
    return params


def is_follow_up(text: str) -> bool:
    q = f" {(text or '').lower()} "
    if len((text or "").split()) <= 8 and any(tok in q for tok in (" it ", " that ", " those ", " this ")):
        return True
    return any(hint in (text or "").lower() for hint in _FOLLOW_HINTS)


def contextualize_query(message: str, session: ChatSession | None, max_messages: int = 8) -> str:
    parts = [message]
    if not session:
        return message
    if is_follow_up(message):
        names = []
        for rec in session.previous_recommendations[-3:]:
            name = rec.get("api_name") or rec.get("tool_id")
            if name:
                names.append(str(name))
        if names:
            parts.append("Previously discussed APIs: " + ", ".join(names))
        if session.extracted_parameters:
            amount = session.extracted_parameters.get("amount")
            if amount:
                parts.append(f"Known amount: {amount}")
    history = session.messages[-max_messages:]
    if history and is_follow_up(message):
        prior = " ".join(m.content for m in history if m.role == "user")[-400:]
        if prior:
            parts.append("Earlier user messages: " + prior)
    return "\n".join(parts)


def history_text(session: ChatSession | None, max_messages: int = 8) -> str:
    if not session:
        return ""
    lines = []
    for message in session.messages[-max_messages:]:
        lines.append(f"{message.role}: {message.content}")
    return "\n".join(lines)


def action_verbs(query: str) -> list[str]:
    q = (query or "").lower()
    found: list[tuple[int, str]] = []
    for verb in _ACTIONS:
        index = q.find(verb)
        if index >= 0:
            found.append((index, verb))
    found.sort()
    verbs: list[str] = []
    for _, verb in found:
        if verb not in verbs:
            verbs.append(verb)
    return verbs


def pick_tool_for_verb(verb: str, tools: list[ApiTool], used: set[str]) -> ApiTool | None:
    ranked: list[tuple[int, ApiTool]] = []
    for tool in tools:
        if tool.tool_id in used:
            continue
        blob = f"{tool.name} {tool.tool_id} {tool.description} {tool.endpoint}".lower()
        score = blob.count(verb)
        if verb == "get" and tool.http_method == "GET":
            score += 1
        if verb == "create" and tool.http_method == "POST" and "create" in blob:
            score += 2
        if score:
            ranked.append((score, tool))
    ranked.sort(key=lambda item: item[0], reverse=True)
    return ranked[0][1] if ranked else None


def heuristic_steps(query: str, tools: list[ApiTool]) -> list[ApiTool]:
    verbs = action_verbs(query)
    if len(verbs) < 2:
        return []
    used: set[str] = set()
    ordered: list[ApiTool] = []
    for verb in verbs[:4]:
        tool = pick_tool_for_verb(verb, tools, used)
        if tool:
            used.add(tool.tool_id)
            ordered.append(tool)
    return ordered if len(ordered) >= 2 else []
