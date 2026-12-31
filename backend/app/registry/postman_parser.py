from __future__ import annotations

import json
from typing import Any
from urllib.parse import urlparse

from app.registry.ids import classify_risk, namespaced_id, slug
from app.registry.models import ApiTool, ParameterSpec, ResponseExample
from app.registry.openapi_parser import SpecParseError, flatten_body_fields


def parse_postman(document: dict[str, Any] | str, source_reference: str = "") -> list[ApiTool]:
    if isinstance(document, str):
        try:
            document = json.loads(document)
        except json.JSONDecodeError as exc:
            raise SpecParseError(f"Invalid Postman JSON: {exc}") from exc
    if not isinstance(document, dict):
        raise SpecParseError("Postman collection must be an object")
    info = document.get("info") or {}
    schema = str(info.get("schema") or "")
    if "collection" not in schema.lower() and "item" not in document:
        raise SpecParseError("Not a Postman Collection v2 document")
    service = str(info.get("name") or "postman")
    tools: list[ApiTool] = []
    used_ids: set[str] = set()
    _walk_items(document.get("item") or [], service, [], tools, used_ids, source_reference)
    return tools


def _walk_items(items: list[Any], service: str, folders: list[str], tools: list[ApiTool], used_ids: set[str], source_reference: str) -> None:
    for item in items:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or "request")
        nested = item.get("item")
        if isinstance(nested, list):
            _walk_items(nested, service, folders + [name], tools, used_ids, source_reference)
            continue
        request = item.get("request")
        if not request or isinstance(request, str):
            continue
        tools.append(_request_to_tool(service, folders, name, item, used_ids, source_reference))


def _request_to_tool(service: str, folders: list[str], name: str, item: dict[str, Any], used_ids: set[str], source_reference: str) -> ApiTool:
    request = item.get("request") or {}
    method = str(request.get("method") or "GET").upper()
    url = request.get("url") or {}
    raw_url, path, query_params, base_url = _parse_url(url)
    description = _as_text(request.get("description") or item.get("description") or name)
    category = folders[-1] if folders else "general"
    tool_id = namespaced_id(service, category, slug(name))
    suffix = 2
    base = tool_id
    while tool_id in used_ids:
        tool_id = f"{base}_{suffix}"
        suffix += 1
    used_ids.add(tool_id)

    path_params: list[ParameterSpec] = []
    if isinstance(url, dict):
        for variable in url.get("variable") or []:
            if not isinstance(variable, dict):
                continue
            key = str(variable.get("key") or "")
            if key:
                path_params.append(
                    ParameterSpec(
                        name=key,
                        location="path",
                        required=True,
                        description=_as_text(variable.get("description") or ""),
                        example=variable.get("value"),
                        origin="documented",
                    )
                )
    for segment in path.strip("/").split("/"):
        if segment.startswith(":") or (segment.startswith("{") and segment.endswith("}")):
            key = segment.strip(":{}")
            if key and all(p.name != key for p in path_params):
                path_params.append(ParameterSpec(name=key, location="path", required=True, origin="documented"))

    headers: list[ParameterSpec] = []
    for header in request.get("header") or []:
        if not isinstance(header, dict) or header.get("disabled"):
            continue
        key = str(header.get("key") or "")
        if key:
            headers.append(
                ParameterSpec(
                    name=key,
                    location="header",
                    required=key.lower() in {"authorization", "content-type", "paypal-request-id"},
                    description=_as_text(header.get("description") or ""),
                    example=header.get("value"),
                    origin="documented",
                )
            )

    body_params: list[ParameterSpec] = []
    request_body_schema: dict[str, Any] | None = None
    example_request: Any = None
    body_origin = "unknown"
    body = request.get("body") or {}
    if isinstance(body, dict) and body.get("mode") == "raw":
        raw = body.get("raw")
        if isinstance(raw, str) and raw.strip():
            try:
                example_request = json.loads(raw)
                body_origin = "inferred_from_example"
                request_body_schema = infer_schema(example_request)
                body_params = flatten_body_fields(request_body_schema, required=False)
                for param in body_params:
                    param.origin = "inferred_from_example"
                    param.required = False
            except json.JSONDecodeError:
                example_request = raw

    responses: list[ResponseExample] = []
    for response in item.get("response") or []:
        if not isinstance(response, dict):
            continue
        code = response.get("code")
        body_text = response.get("body")
        parsed_body: Any = None
        source = "unknown"
        if isinstance(body_text, str) and body_text.strip():
            try:
                parsed_body = json.loads(body_text)
                source = "documented"
            except json.JSONDecodeError:
                parsed_body = body_text
                source = "documented"
        status = int(code) if isinstance(code, int) else None
        responses.append(
            ResponseExample(
                status_code=status,
                description=str(response.get("name") or ""),
                body=parsed_body,
                source=source if parsed_body is not None else "unknown",
            )
        )

    return ApiTool(
        tool_id=tool_id,
        name=name,
        service=service,
        category=category,
        description=description,
        http_method=method,
        endpoint=path or raw_url,
        base_url=base_url,
        path_parameters=path_params,
        query_parameters=query_params,
        header_parameters=headers,
        body_parameters=body_params,
        request_body_schema=request_body_schema,
        request_body_origin=body_origin,  # type: ignore[arg-type]
        example_request=example_request,
        documented_responses=responses,
        aliases=[name, *folders],
        example_queries=[name, description[:160], f"{method} {path}"],
        risk=classify_risk(method, name, description),  # type: ignore[arg-type]
        source_type="postman",
        source_reference=source_reference or "demonstration_or_imported_postman_collection",
        tags=folders,
    )


def _parse_url(url: Any) -> tuple[str, str, list[ParameterSpec], str]:
    query_params: list[ParameterSpec] = []
    if isinstance(url, str):
        parsed = urlparse(url)
        path = parsed.path or url
        base = f"{parsed.scheme}://{parsed.netloc}" if parsed.scheme and parsed.netloc else "https://api-m.sandbox.paypal.com"
        return url, path, query_params, base
    if not isinstance(url, dict):
        return "", "/", query_params, "https://api-m.sandbox.paypal.com"
    raw = str(url.get("raw") or "")
    path_parts = url.get("path") or []
    if isinstance(path_parts, list):
        path = "/" + "/".join(str(p).lstrip("/") for p in path_parts if p is not None)
    else:
        path = str(path_parts or "")
        if path and not path.startswith("/"):
            path = "/" + path
    host = url.get("host") or []
    protocol = str(url.get("protocol") or "https")
    if isinstance(host, list) and host:
        base = f"{protocol}://{'.'.join(str(h) for h in host)}"
    elif isinstance(host, str) and host:
        base = f"{protocol}://{host}"
    else:
        parsed = urlparse(raw)
        base = f"{parsed.scheme}://{parsed.netloc}" if parsed.scheme and parsed.netloc else "https://api-m.sandbox.paypal.com"
        if not path and parsed.path:
            path = parsed.path
    for q in url.get("query") or []:
        if not isinstance(q, dict) or q.get("disabled"):
            continue
        key = str(q.get("key") or "")
        if key:
            query_params.append(
                ParameterSpec(
                    name=key,
                    location="query",
                    required=False,
                    description=_as_text(q.get("description") or ""),
                    example=q.get("value"),
                    origin="documented",
                )
            )
    return raw, path or "/", query_params, base


def infer_schema(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return {"type": "object", "properties": {k: infer_schema(v) for k, v in value.items()}}
    if isinstance(value, list):
        item = infer_schema(value[0]) if value else {"type": "string"}
        return {"type": "array", "items": item}
    if isinstance(value, bool):
        return {"type": "boolean"}
    if isinstance(value, int):
        return {"type": "integer"}
    if isinstance(value, float):
        return {"type": "number"}
    return {"type": "string"}


def _as_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        return str(value.get("content") or "")
    return str(value or "")
