from __future__ import annotations

import json
import logging
import os
from contextlib import asynccontextmanager
from time import perf_counter
from typing import Any, Iterator
from uuid import uuid4

from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from app.config import get_settings
from app.llm.ollama_client import OllamaError
from app.observability.traces import TraceRecord
from app.registry.general_parser import SpecParseError
from app.runtime import runtime
from app.sessions.manager import SessionLimitError, SessionNotFoundError
from app.sessions.models import ChatMessage
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

OLLAMA_HELP = (
    "Local Ollama is unreachable or the configured model is not installed. "
    "Install Ollama, run `ollama pull qwen3:latest` and `ollama pull qwen3-embedding:0.6b`, "
    "then start the Ollama service. This application does not use a cloud LLM or cloud embeddings."
)


class ChatRequest(BaseModel):
    session_id: str
    message: str = Field(min_length=1, max_length=8000)


class SessionCreateRequest(BaseModel):
    title: str | None = None


class SessionPatchRequest(BaseModel):
    title: str | None = None


def ollama_ready() -> bool:
    status = runtime.ollama_status or {}
    return bool(status.get("reachable") and status.get("model_installed"))


@asynccontextmanager
async def lifespan(_: FastAPI):
    skip = os.getenv("AGENT_SKIP_OLLAMA", "").lower() in {"1", "true", "yes"}
    runtime.boot(verify_ollama=not skip)
    yield


app = FastAPI(
    title="Scalable Agentic API Recommender",
    description="Local retrieval-driven API recommender (router, retriever, advisor). Spec responses are expected results, not live execution.",
    version="1.0.0",
    lifespan=lifespan,
)

settings = get_settings()
app.add_middleware(
    CORSMiddleware,
    allow_origins=[settings.frontend_origin, "http://127.0.0.1:5173", "http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(SessionNotFoundError)
async def missing_session(_: Any, exc: SessionNotFoundError) -> JSONResponse:
    return JSONResponse({"detail": f"Session not found: {exc}"}, status_code=404)


@app.exception_handler(SessionLimitError)
async def session_limit(_: Any, exc: SessionLimitError) -> JSONResponse:
    return JSONResponse(
        {
            "detail": str(exc),
            "session_count": len(exc.sessions),
            "sessions": [{"id": s.id, "title": s.title} for s in exc.sessions],
        },
        status_code=409,
    )


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok" if ollama_ready() else "degraded",
        "ollama": runtime.ollama_status,
        "tool_count": runtime.registry.count(),
        "retrieval_mode": runtime.retriever.mode,
        "embedding_model": runtime.settings.ollama_embedding_model,
        "disclaimer": "API recommendation mode — no external API operations are executed.",
    }


@app.get("/api/system/status")
def system_status() -> dict[str, Any]:
    return {
        **runtime.public_config(),
        "ollama": runtime.ollama_status,
        "tool_count": runtime.registry.count(),
        "services": runtime.registry.services(),
        "categories": runtime.registry.categories(),
        "knowledge_documents": runtime.knowledge.documents(),
        "session_count": runtime.sessions.count(),
        "max_sessions": runtime.settings.max_chat_sessions,
        "help": None if ollama_ready() else OLLAMA_HELP,
        "disclaimer": "API recommendation mode — no external API operations are executed.",
    }


@app.get("/api/tools")
def list_tools(service: str | None = None, category: str | None = None) -> dict[str, Any]:
    tools = runtime.registry.list_tools()
    if service:
        tools = [t for t in tools if service.lower() in t.service.lower()]
    if category:
        tools = [t for t in tools if category.lower() in t.category.lower()]
    return {
        "count": len(tools),
        "tools": [
            {
                "tool_id": t.tool_id,
                "name": t.name,
                "service": t.service,
                "category": t.category,
                "http_method": t.http_method,
                "endpoint": t.endpoint,
                "description": t.description[:240],
                "risk": t.risk,
            }
            for t in tools
        ],
    }


@app.get("/api/tools/categories")
def tool_categories() -> dict[str, Any]:
    return {"services": runtime.registry.services(), "categories": runtime.registry.categories()}


@app.get("/api/tools/{tool_id:path}")
def get_tool(tool_id: str) -> dict[str, Any]:
    tool = runtime.registry.get(tool_id)
    if not tool:
        raise HTTPException(404, f"Unknown tool_id {tool_id}")
    return tool.model_dump()


@app.post("/api/tools/import")
async def import_tools(file: UploadFile = File(...)) -> dict[str, Any]:
    payload = await _read_upload(file)
    try:
        tools = runtime.registry.import_bytes(payload, filename=file.filename or "upload")
    except SpecParseError as exc:
        raise HTTPException(400, str(exc)) from exc
    runtime.retriever.rebuild()
    return {"imported": len(tools), "total": runtime.registry.count(), "retrieval_mode": runtime.retriever.mode}


@app.post("/api/knowledge/import")
async def import_knowledge(file: UploadFile = File(...)) -> dict[str, Any]:
    payload = await _read_upload(file)
    name = file.filename or "document.txt"
    if not name.lower().endswith((".md", ".txt", ".pdf")):
        raise HTTPException(400, "Knowledge import accepts PDF, Markdown, or text files")
    count = runtime.knowledge.import_bytes(payload, name)
    return {"chunks": count, "documents": runtime.knowledge.documents()}


@app.get("/api/sessions")
def list_sessions() -> dict[str, Any]:
    sessions = runtime.sessions.list_sessions()
    return {"count": len(sessions), "max": runtime.settings.max_chat_sessions, "sessions": [_session_summary(s) for s in sessions]}


@app.post("/api/sessions")
def create_session(body: SessionCreateRequest | None = None) -> dict[str, Any]:
    session = runtime.sessions.create(title=(body.title if body else None))
    return _session_summary(session)


@app.get("/api/sessions/{session_id}")
def get_session(session_id: str) -> dict[str, Any]:
    session = runtime.sessions.get(session_id)
    data = _session_summary(session)
    data["messages"] = [m.model_dump() for m in session.messages]
    data["entities"] = session.entities
    data["extracted_parameters"] = session.extracted_parameters
    data["pending_clarification"] = session.pending_clarification
    return data


@app.patch("/api/sessions/{session_id}")
def patch_session(session_id: str, body: SessionPatchRequest) -> dict[str, Any]:
    session = runtime.sessions.update(session_id, title=body.title)
    return _session_summary(session)


@app.delete("/api/sessions/{session_id}")
def delete_session(session_id: str) -> dict[str, str]:
    runtime.sessions.delete(session_id)
    return {"status": "deleted"}


@app.post("/api/sessions/{session_id}/clear")
def clear_session(session_id: str) -> dict[str, Any]:
    return _session_summary(runtime.sessions.clear(session_id))


@app.get("/api/sessions/{session_id}/traces")
def session_traces(session_id: str) -> dict[str, Any]:
    session = runtime.sessions.get(session_id)
    return {"session_id": session_id, "traces": session.traces[-20:]}


@app.post("/api/chat")
def chat(body: ChatRequest) -> dict[str, Any]:
    payload: dict[str, Any] | None = None
    for event in _run_chat_events(body.session_id, body.message):
        if event.get("type") == "error":
            raise HTTPException(int(event.get("status") or 500), event.get("detail") or "Chat failed")
        if event.get("type") == "done":
            payload = event.get("payload")
    if not payload:
        raise HTTPException(500, "The agent failed to produce a recommendation. No external API was executed.")
    return payload


@app.post("/api/chat/stream")
def chat_stream(body: ChatRequest) -> StreamingResponse:
    def events() -> Iterator[str]:
        for event in _run_chat_events(body.session_id, body.message):
            yield f"data: {json.dumps(event, default=str)}\n\n"

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive", "X-Accel-Buffering": "no"},
    )


def _run_chat_events(session_id: str, message: str) -> Iterator[dict[str, Any]]:
    if runtime.graph is None:
        yield {"type": "error", "status": 503, "detail": "Agent graph is not initialized"}
        return
    runtime.sessions.get(session_id)
    lock = runtime.sessions.lock_for(session_id)
    started = perf_counter()
    request_id = str(uuid4())
    with lock:
        yield {"type": "status", "text": "Stored your message in the session."}
        runtime.sessions.add_message(session_id, ChatMessage(role="user", content=message))
        state: dict[str, Any] = {
            "session_id": session_id,
            "user_message": message,
            "request_id": request_id,
            "warnings": [],
            "retry_count": 0,
        }
        yield {"type": "status", "text": "Starting the agent (router → retriever → advisor)."}
        try:
            for event in runtime.graph.stream(state, {"recursion_limit": runtime.settings.max_agent_steps}, stream_mode="updates"):
                if not isinstance(event, dict):
                    continue
                for node, update in event.items():
                    if isinstance(update, dict):
                        state.update(update)
                    for line in _status_lines(str(node), update if isinstance(update, dict) else {}):
                        yield {"type": "status", "text": line}
        except OllamaError as exc:
            logger.warning("Ollama unavailable during chat: %s", exc)
            yield {"type": "error", "status": 503, "detail": str(exc)}
            return
        except Exception:
            logger.exception("Agent graph failed before a recommendation could be produced")
            yield {"type": "error", "status": 500, "detail": "The agent failed to produce a recommendation. No external API was executed."}
            return
        response = state.get("final_response") or {}
        elapsed = (perf_counter() - started) * 1000
        response["processing_time_ms"] = elapsed
        response["request_id"] = request_id
        response["session_id"] = session_id
        meta = response.get("retrieved_candidates") or {}
        trace = TraceRecord(
            request_id=request_id,
            session_id=session_id,
            request_type=response.get("request_type"),
            retrieval_mode=meta.get("retrieval_mode"),
            total_tool_count=runtime.registry.count(),
            retrieved_candidate_ids=meta.get("final_shortlist") or [],
            selected_tool_ids=meta.get("selected") or [],
            ranking_scores=meta.get("ranking_scores") or {},
            embedding_latency_ms=meta.get("embedding_latency_ms") or 0.0,
            retrieval_latency_ms=meta.get("retrieval_latency_ms") or 0.0,
            llm_latency_ms=state.get("llm_latency_ms") or 0.0,
            retry_count=state.get("retry_count") or 0,
            total_processing_ms=elapsed,
            recommendation_status="clarification" if response.get("clarification_question") else "ok",
            semantic_ids=meta.get("semantic_candidates") or [],
            keyword_ids=meta.get("keyword_candidates") or [],
            warnings=response.get("warnings") or [],
        )
        runtime.observability.add(trace)
        runtime.sessions.add_trace(session_id, trace.model_dump())
        runtime.sessions.add_message(
            session_id,
            ChatMessage(role="assistant", content=response.get("answer_summary") or "", payload=response),
        )
        runtime.sessions.update(
            session_id,
            extracted_parameters=state.get("extracted_parameters") or {},
            pending_clarification=response.get("clarification_question"),
            previous_recommendations=response.get("recommended_apis") or response.get("multi_step_plan") or [],
        )
        yield {"type": "done", "payload": response}


def _status_lines(node: str, update: dict[str, Any]) -> list[str]:
    if node == "router":
        route = update.get("route")
        label = {"recommend": "API discovery", "knowledge": "knowledge retrieval", "system": "system search"}.get(str(route), str(route))
        lines = [f"Router: classified as {label}."]
        amount = (update.get("extracted_parameters") or {}).get("amount")
        if amount:
            lines.append(f"Router: noted amount {amount}.")
        return lines
    if node == "retriever":
        if update.get("system_search_result"):
            matches = (update.get("system_search_result") or {}).get("matches") or []
            return [
                "Retriever: querying registry, config, and session traces.",
                f"Retriever: system search returned {len(matches)} group(s).",
            ]
        if "knowledge_hits" in update and not update.get("retrieved_tool_ids"):
            hits = update.get("knowledge_hits") or []
            if not hits:
                return ["Retriever: searched documents — no matching chunks."]
            names = ", ".join(sorted({str(h.get("document_name") or "document") for h in hits}))
            return [f"Retriever: found {len(hits)} knowledge chunk(s) in {names}."]
        ids = update.get("retrieved_tool_ids") or []
        mode = update.get("retrieval_mode") or "hybrid"
        if ids:
            return [
                f"Retriever: {mode} search over the tool catalog.",
                f"Retriever: shortlisted {len(ids)} tool(s) — {', '.join(ids[:5])}.",
            ]
        return [f"Retriever: {mode} search found no matching tools."]
    if node == "advisor":
        payload = update.get("final_response") or {}
        kind = payload.get("request_type")
        if kind == "api_plan":
            n = len(payload.get("multi_step_plan") or [])
            return [f"Advisor: assembled a {n}-step plan (not executed)."]
        if kind == "knowledge":
            return ["Advisor: writing an answer from retrieved excerpts."]
        if kind == "system_search":
            return ["Advisor: formatting system search results."]
        if kind == "clarification":
            return ["Advisor: asking for a missing required value."]
        recs = payload.get("recommended_apis") or []
        if recs:
            return [f"Advisor: ranked {len(recs)} API recommendation(s)."]
        return ["Advisor: finished — no live API was called."]
    return [f"{node}: working…"]


async def _read_upload(file: UploadFile) -> bytes:
    payload = await file.read()
    if len(payload) > runtime.settings.max_upload_bytes:
        raise HTTPException(413, "Upload exceeds the configured size limit")
    return payload


def _session_summary(session: Any) -> dict[str, Any]:
    return {
        "id": session.id,
        "title": session.title,
        "created_at": session.created_at,
        "last_accessed_at": session.last_accessed_at,
        "message_count": len(session.messages),
    }


DIST_DIR = Path(__file__).resolve().parents[2] / "frontend" / "dist"
if DIST_DIR.exists():
    assets = DIST_DIR / "assets"
    if assets.exists():
        app.mount("/assets", StaticFiles(directory=assets), name="assets")

    @app.get("/")
    def frontend_index():
        return FileResponse(DIST_DIR / "index.html")
