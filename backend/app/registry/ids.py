from __future__ import annotations

import re

_NON_ALNUM = re.compile(r"[^a-z0-9]+")


def slug(value: str) -> str:
    value = value.strip().lower().replace(" ", "_")
    value = _NON_ALNUM.sub("_", value)
    return value.strip("_") or "tool"


def namespaced_id(service: str, category: str, operation: str) -> str:
    parts = [slug(service)]
    cat = slug(category) if category else ""
    op = slug(operation)
    if cat and cat not in {parts[0], op}:
        parts.append(cat)
    parts.append(op)
    return ".".join(parts)


def classify_risk(method: str, name: str, description: str) -> str:
    method = method.upper()
    blob = f"{name} {description}".lower()
    if any(token in blob for token in ("delete", "cancel", "refund", "void", "revoke")):
        return "destructive"
    if method in {"GET", "HEAD", "OPTIONS"}:
        return "read"
    if method in {"POST", "PUT", "PATCH"}:
        return "write"
    if method == "DELETE":
        return "destructive"
    return "unknown"
