from __future__ import annotations

from typing import Any

from app.registry.models import ApiTool, ParameterSpec

PLACEHOLDER_HEADERS = {
    "Authorization": "Bearer YOUR_ACCESS_TOKEN",
    "Content-Type": "application/json",
}


def missing_required(tool: ApiTool, values: dict[str, Any]) -> list[str]:
    return [p.name for p in tool.required_parameters() if not has_value(values, p)]


def has_value(values: dict[str, Any], param: ParameterSpec) -> bool:
    if param.name in values and values[param.name] not in (None, "", []):
        return True
    if param.location == "body":
        nested = dig(values, param.name) or dig(values.get("body") or {}, param.name)
        return nested not in (None, "", [], {})
    return False


def dig(data: Any, path: str) -> Any:
    current = data
    for part in path.split("."):
        if isinstance(current, dict) and part in current:
            current = current[part]
        else:
            return None
    return current


def validate_against_schema(value: Any, schema: dict[str, Any] | None, path: str = "") -> list[str]:
    if not schema:
        return []
    errors: list[str] = []
    expected = schema.get("type")
    nullable = bool(schema.get("nullable"))
    if value is None:
        return [] if nullable else [f"{path or 'value'} is required"]
    if expected == "object" and not isinstance(value, dict):
        return [f"{path or 'value'} should be an object"]
    if expected == "array" and not isinstance(value, list):
        return [f"{path or 'value'} should be an array"]
    if expected == "string" and not isinstance(value, str):
        errors.append(f"{path or 'value'} should be a string")
    if expected == "number" and not isinstance(value, (int, float)):
        errors.append(f"{path or 'value'} should be a number")
    if expected == "integer" and not isinstance(value, int):
        errors.append(f"{path or 'value'} should be an integer")
    if expected == "boolean" and not isinstance(value, bool):
        errors.append(f"{path or 'value'} should be a boolean")
    if "enum" in schema and value not in schema["enum"]:
        errors.append(f"{path or 'value'} must be one of {schema['enum']}")
    if isinstance(value, (int, float)):
        if "minimum" in schema and value < schema["minimum"]:
            errors.append(f"{path or 'value'} is below minimum {schema['minimum']}")
        if "maximum" in schema and value > schema["maximum"]:
            errors.append(f"{path or 'value'} is above maximum {schema['maximum']}")
    if expected == "object" and isinstance(value, dict):
        properties = schema.get("properties") or {}
        for key in schema.get("required") or []:
            if key not in value or value[key] in (None, ""):
                errors.append(f"{path + '.' if path else ''}{key} is required")
        for key, child in properties.items():
            if key in value and isinstance(child, dict):
                errors.extend(validate_against_schema(value[key], child, f"{path}.{key}" if path else key))
    if expected == "array" and isinstance(value, list) and isinstance(schema.get("items"), dict):
        for i, item in enumerate(value):
            errors.extend(validate_against_schema(item, schema["items"], f"{path}[{i}]"))
    return errors


def build_path(endpoint: str, values: dict[str, Any]) -> str:
    path = endpoint
    for key, value in values.items():
        path = path.replace("{" + key + "}", str(value)).replace(":" + key, str(value))
    return path


def assign_nested(target: dict[str, Any], path: str, value: Any) -> None:
    parts = path.split(".")
    current = target
    for part in parts[:-1]:
        current = current.setdefault(part, {})
    current[parts[-1]] = value


def nested_from_flat(values: dict[str, Any]) -> dict[str, Any]:
    body: dict[str, Any] = {}
    for key, value in values.items():
        if key == "body" and isinstance(value, dict):
            body.update(value)
        elif "." in key:
            assign_nested(body, key, value)
    return body


def build_curl(tool: ApiTool, values: dict[str, Any]) -> str:
    import json

    path = build_path(tool.endpoint, values)
    url = f"{tool.base_url.rstrip('/')}{path}"
    query = []
    for param in tool.query_parameters:
        value = values.get(param.name)
        if value not in (None, ""):
            query.append(f"{param.name}={value}")
    if query:
        url += ("&" if "?" in url else "?") + "&".join(query)
    parts = [f"curl -X {tool.http_method} '{url}'"]
    for header, placeholder in PLACEHOLDER_HEADERS.items():
        parts.append(f"-H '{header}: {placeholder}'")
    body = values.get("body")
    if body is None:
        body = nested_from_flat(values)
    if tool.http_method in {"POST", "PUT", "PATCH"} and body:
        parts.append(f"--data '{json.dumps(body, ensure_ascii=False)}'")
    return " \\\n  ".join(parts)
