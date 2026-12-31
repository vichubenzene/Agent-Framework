from __future__ import annotations

from typing import Any

import yaml

from app.registry.ids import classify_risk, namespaced_id, slug
from app.registry.models import ApiTool, ParameterSpec, ResponseExample


class SpecParseError(ValueError):
    pass


def parse_openapi(document: dict[str, Any] | str, source_reference: str = "") -> list[ApiTool]:
    if isinstance(document, str):
        document = _load_text(document)
    if not isinstance(document, dict):
        raise SpecParseError("OpenAPI document must be an object")
    if "openapi" not in document and "swagger" not in document:
        raise SpecParseError("Not an OpenAPI or Swagger document")
    info = document.get("info") or {}
    service = str(info.get("title") or "api")
    servers = document.get("servers") or []
    base_url = "https://api-m.sandbox.paypal.com"
    if servers and isinstance(servers[0], dict) and servers[0].get("url"):
        base_url = str(servers[0]["url"]).rstrip("/")
    paths = document.get("paths") or {}
    tools: list[ApiTool] = []
    used_ids: set[str] = set()
    for path, methods in paths.items():
        if not isinstance(methods, dict):
            continue
        path_params = methods.get("parameters") or []
        for method, operation in methods.items():
            if method.lower() not in {"get", "post", "put", "patch", "delete", "head", "options"}:
                continue
            if not isinstance(operation, dict):
                continue
            tools.append(
                _operation_to_tool(
                    service=service,
                    base_url=base_url,
                    path=str(path),
                    method=method.upper(),
                    operation=operation,
                    path_item_params=path_params if isinstance(path_params, list) else [],
                    document=document,
                    source_reference=source_reference,
                    used_ids=used_ids,
                )
            )
    return tools


def _load_text(text: str) -> dict[str, Any]:
    text = text.lstrip("\ufeff")
    try:
        data = yaml.safe_load(text)
    except Exception as exc:
        raise SpecParseError(f"Unable to parse OpenAPI YAML/JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise SpecParseError("OpenAPI document must be an object")
    return data


def _operation_to_tool(
    *,
    service: str,
    base_url: str,
    path: str,
    method: str,
    operation: dict[str, Any],
    path_item_params: list[Any],
    document: dict[str, Any],
    source_reference: str,
    used_ids: set[str],
) -> ApiTool:
    op_id = str(operation.get("operationId") or f"{method.lower()}_{path}")
    tags = [str(t) for t in (operation.get("tags") or [])]
    category = tags[0] if tags else slug(path.strip("/").split("/")[0] if path.strip("/") else "general")
    name = str(operation.get("summary") or op_id)
    description = str(operation.get("description") or name)
    tool_id = _unique_id(namespaced_id(service, category, op_id), used_ids)

    parameters: list[ParameterSpec] = []
    raw_params = list(path_item_params) + list(operation.get("parameters") or [])
    for raw in raw_params:
        resolved = resolve_ref(raw, document) if isinstance(raw, dict) else None
        if not isinstance(resolved, dict):
            continue
        loc = str(resolved.get("in") or "query")
        if loc not in {"path", "query", "header", "cookie"}:
            loc = "query"
        schema = resolved.get("schema") or {}
        if isinstance(schema, dict):
            schema = resolve_tree(resolve_ref(schema, document) or schema, document)
        parameters.append(
            ParameterSpec(
                name=str(resolved.get("name") or "param"),
                location=loc,  # type: ignore[arg-type]
                required=bool(resolved.get("required") or loc == "path"),
                description=str(resolved.get("description") or ""),
                value_schema=schema if isinstance(schema, dict) else {},
                example=resolved.get("example"),
                origin="documented",
            )
        )

    body_params: list[ParameterSpec] = []
    request_body_schema: dict[str, Any] | None = None
    example_request: Any = None
    body_origin = "unknown"
    request_body = operation.get("requestBody")
    if isinstance(request_body, dict):
        request_body = resolve_ref(request_body, document) or request_body
        content = request_body.get("content") or {}
        json_content = content.get("application/json") or next(iter(content.values()), None)
        if isinstance(json_content, dict):
            schema = json_content.get("schema")
            if isinstance(schema, dict):
                request_body_schema = resolve_tree(resolve_ref(schema, document) or schema, document)
                body_origin = "documented"
                body_params = flatten_body_fields(request_body_schema, required=bool(request_body.get("required")))
            example_request = json_content.get("example")
            examples = json_content.get("examples")
            if example_request is None and isinstance(examples, dict):
                first = next(iter(examples.values()), None)
                if isinstance(first, dict):
                    example_request = first.get("value")

    documented_responses: list[ResponseExample] = []
    responses = operation.get("responses") or {}
    if isinstance(responses, dict):
        for code, payload in responses.items():
            if not isinstance(payload, dict):
                continue
            payload = resolve_ref(payload, document) or payload
            status = _status_code(code)
            body = None
            source = "unknown"
            content = payload.get("content") or {}
            json_content = content.get("application/json") or next(iter(content.values()), None) if content else None
            if isinstance(json_content, dict):
                if "example" in json_content:
                    body = json_content["example"]
                    source = "documented"
                elif isinstance(json_content.get("examples"), dict):
                    first = next(iter(json_content["examples"].values()), None)
                    if isinstance(first, dict) and "value" in first:
                        body = first["value"]
                        source = "documented"
            documented_responses.append(
                ResponseExample(
                    status_code=status,
                    description=str(payload.get("description") or ""),
                    body=body,
                    source=source if body is not None else ("documented" if status else "unknown"),
                )
            )

    return ApiTool(
        tool_id=tool_id,
        name=name,
        service=service,
        category=str(category),
        description=description,
        http_method=method,
        endpoint=path,
        base_url=base_url,
        path_parameters=[p for p in parameters if p.location == "path"],
        query_parameters=[p for p in parameters if p.location == "query"],
        header_parameters=[p for p in parameters if p.location == "header"],
        body_parameters=body_params,
        request_body_schema=request_body_schema,
        request_body_origin=body_origin,  # type: ignore[arg-type]
        example_request=example_request,
        documented_responses=documented_responses,
        aliases=[a for a in [op_id, name] if a],
        example_queries=[name, description[:160], f"{method} {path}"],
        risk=classify_risk(method, name, description),  # type: ignore[arg-type]
        source_type="openapi",
        source_reference=source_reference,
        tags=tags,
    )


def flatten_body_fields(schema: dict[str, Any] | None, required: bool = False, prefix: str = "") -> list[ParameterSpec]:
    if not isinstance(schema, dict):
        return []
    properties = schema.get("properties")
    required_fields = set(schema.get("required") or [])
    if not isinstance(properties, dict):
        if prefix:
            return [
                ParameterSpec(
                    name=prefix,
                    location="body",
                    required=required,
                    description=str(schema.get("description") or ""),
                    value_schema=schema,
                    origin="documented",
                )
            ]
        return []
    out: list[ParameterSpec] = []
    for name, prop in properties.items():
        if not isinstance(prop, dict):
            continue
        path = f"{prefix}.{name}" if prefix else name
        nested_props = prop.get("properties")
        if isinstance(nested_props, dict) and nested_props:
            out.extend(flatten_body_fields(prop, required=name in required_fields, prefix=path))
        else:
            out.append(
                ParameterSpec(
                    name=path,
                    location="body",
                    required=name in required_fields,
                    description=str(prop.get("description") or ""),
                    value_schema=prop,
                    example=prop.get("example"),
                    origin="documented",
                )
            )
    return out


def resolve_ref(node: Any, document: dict[str, Any], seen: set[str] | None = None) -> Any:
    if not isinstance(node, dict) or "$ref" not in node:
        return node
    ref = str(node["$ref"])
    seen = seen or set()
    if ref in seen:
        return {k: v for k, v in node.items() if k != "$ref"}
    seen.add(ref)
    if not ref.startswith("#/"):
        return node
    current: Any = document
    for part in ref[2:].split("/"):
        part = part.replace("~1", "/").replace("~0", "~")
        if isinstance(current, dict) and part in current:
            current = current[part]
        else:
            return node
    if isinstance(current, dict):
        merged = dict(current)
        for key, value in node.items():
            if key != "$ref":
                merged[key] = value
        if "$ref" in merged:
            return resolve_ref(merged, document, seen)
        return merged
    return current


def resolve_tree(node: Any, document: dict[str, Any], depth: int = 0) -> Any:
    if depth > 8:
        return node
    if isinstance(node, dict):
        if "$ref" in node:
            node = resolve_ref(node, document) or node
            if not isinstance(node, dict):
                return node
        return {key: resolve_tree(value, document, depth + 1) for key, value in node.items() if key != "$ref"}
    if isinstance(node, list):
        return [resolve_tree(item, document, depth + 1) for item in node[:30]]
    return node


def _unique_id(candidate: str, used: set[str]) -> str:
    tool_id = candidate
    i = 2
    while tool_id in used:
        tool_id = f"{candidate}_{i}"
        i += 1
    used.add(tool_id)
    return tool_id


def _status_code(code: str) -> int | None:
    try:
        value = int(code)
    except (TypeError, ValueError):
        return None
    if 100 <= value <= 599:
        return value
    return None
