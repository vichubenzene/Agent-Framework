from __future__ import annotations

from app.agent.context import classify_route, contextualize_query, extract_parameters
from app.agent.graph import build_graph
from app.agent.nodes import AgentDependencies, advisor_agent, retrieval_agent, router_agent
from app.agent.state import AgentState
from app.config import Settings
from app.llm.schemas import AdvisorPick
from app.registry.models import ApiTool, ParameterSpec
from app.registry.registry import ToolRegistry
from app.retrieval.hybrid import Candidate, RetrievalResult
from app.sessions.manager import SessionLimitError, SessionManager
from app.sessions.models import ChatMessage
from app.tools.knowledge_rag import KnowledgeRAG


class _FakeRetriever:
    mode = "keyword"

    def __init__(self, ids: list[str] | None = None) -> None:
        self._ids = ids or ["svc.invoices.create"]

    def search(self, query: str, top_k: int = 5) -> RetrievalResult:
        return RetrievalResult(
            candidates=[Candidate(tool_id=i, rrf_score=1.2 - n * 0.1) for n, i in enumerate(self._ids)],
            semantic_ids=[],
            keyword_ids=list(self._ids),
            mode="keyword",
            latency_ms=1.0,
            total_tools=len(self._ids),
        )


class _FakeLLM:
    def generate_json(self, *args, **kwargs):
        raise AssertionError("LLM should not run when use_llm_advisor is false")

    def generate_text(self, *args, **kwargs):
        raise AssertionError("LLM should not run when use_llm_advisor is false")


class _OffEmbedder:
    available = False


def _tools() -> list[ApiTool]:
    return [
        ApiTool(
            tool_id="svc.invoices.create",
            name="Create Invoice",
            service="demo",
            category="invoicing",
            description="Create a draft invoice",
            http_method="POST",
            endpoint="/v2/invoicing/invoices",
        ),
        ApiTool(
            tool_id="svc.invoices.send",
            name="Send Invoice",
            service="demo",
            category="invoicing",
            description="Send an invoice to the recipient",
            http_method="POST",
            endpoint="/v2/invoicing/invoices/{invoice_id}/send",
            path_parameters=[ParameterSpec(name="invoice_id", location="path", required=True)],
        ),
    ]


def _deps(ids: list[str] | None = None) -> AgentDependencies:
    registry = ToolRegistry()
    registry.add_tools(_tools())
    settings = Settings(use_llm_advisor=False)
    knowledge = KnowledgeRAG(_OffEmbedder(), settings)  # type: ignore[arg-type]
    return AgentDependencies(
        llm=_FakeLLM(),  # type: ignore[arg-type]
        retriever=_FakeRetriever(ids),  # type: ignore[arg-type]
        registry=registry,
        sessions=SessionManager(),
        knowledge=knowledge,
        settings=settings,
        config_public={"retrieval_mode": "keyword", "ollama_model": "qwen3:latest"},
    )


def test_router_sends_api_questions_to_recommend():
    deps = _deps()
    out = router_agent({"user_message": "Recommend the API to create a draft invoice"}, deps)
    assert out["route"] == "recommend"


def test_router_sends_status_questions_to_system():
    deps = _deps()
    out = router_agent({"user_message": "How many registered tools are loaded?"}, deps)
    assert out["route"] == "system"


def test_router_sends_available_tools_to_system():
    deps = _deps()
    out = router_agent({"user_message": "What tools are available for invoices?"}, deps)
    assert out["route"] == "system"


def test_router_sends_how_does_to_knowledge():
    deps = _deps()
    out = router_agent({"user_message": "How does invoicing work?"}, deps)
    assert out["route"] == "knowledge"


def test_router_keeps_how_do_i_as_recommend():
    deps = _deps()
    out = router_agent({"user_message": "How do I create an invoice?"}, deps)
    assert out["route"] == "recommend"


def test_advisor_uses_retrieval_ranking_without_llm():
    deps = _deps()
    session = deps.sessions.create()
    state: AgentState = {
        "session_id": session.id,
        "user_message": "create a draft invoice",
        "route": "recommend",
        "retrieved_tool_ids": ["svc.invoices.create"],
        "ranking_scores": {"svc.invoices.create": 1.2},
        "warnings": [],
        "extracted_parameters": {},
    }
    out = advisor_agent(state, deps)
    recs = out["final_response"]["recommended_apis"]
    assert recs[0]["tool_id"] == "svc.invoices.create"
    assert recs[0]["execution"] == "not_executed"
    assert out["final_response"]["agents"] == ["router", "retriever", "advisor"]


def test_graph_returns_a_recommendation():
    deps = _deps()
    session = deps.sessions.create()
    graph = build_graph(deps)
    result = graph.invoke(
        {
            "session_id": session.id,
            "user_message": "Recommend the API to create a draft invoice",
            "warnings": [],
        }
    )
    recs = result["final_response"]["recommended_apis"]
    assert recs[0]["http_method"] == "POST"
    assert "invoice" in recs[0]["endpoint"]


def test_multi_step_plan_from_create_and_send():
    deps = _deps(["svc.invoices.create", "svc.invoices.send"])
    session = deps.sessions.create()
    graph = build_graph(deps)
    result = graph.invoke(
        {
            "session_id": session.id,
            "user_message": "Create and send an invoice for $50",
            "warnings": [],
        }
    )
    payload = result["final_response"]
    assert payload["request_type"] == "api_plan"
    assert len(payload["multi_step_plan"]) >= 2
    assert payload["multi_step_plan"][1]["depends_on"] == [1]
    assert payload["recommended_apis"] == []
    assert result["extracted_parameters"]["amount"] == "50"


def test_parameter_extraction_from_amount():
    params = extract_parameters("Create an invoice for $50")
    assert params["amount"] == "50"
    assert params["currency"] == "USD"


def test_follow_up_uses_conversation_context():
    deps = _deps()
    session = deps.sessions.create()
    deps.sessions.add_message(session.id, ChatMessage(role="user", content="Create an invoice for $50"))
    deps.sessions.update(session.id, extracted_parameters={"amount": "50"}, previous_recommendations=[{"api_name": "Create Invoice"}])
    session = deps.sessions.get(session.id)
    query = contextualize_query("Change the amount to $100", session)
    assert "Create Invoice" in query
    merged = extract_parameters("Change the amount to $100", session.extracted_parameters)
    assert merged["amount"] == "100"


def test_knowledge_route_returns_excerpts():
    deps = _deps()
    deps.knowledge.import_bytes(
        b"Invoicing works by creating a draft invoice first, then sending it to the recipient.",
        "guide.md",
    )
    session = deps.sessions.create()
    graph = build_graph(deps)
    result = graph.invoke({"session_id": session.id, "user_message": "How does invoicing work?", "warnings": []})
    payload = result["final_response"]
    assert payload["request_type"] == "knowledge"
    assert payload["knowledge_hits"]
    assert "guide.md" in payload["knowledge_hits"][0]["document_name"]


def test_system_search_lists_registry():
    deps = _deps()
    session = deps.sessions.create()
    graph = build_graph(deps)
    result = graph.invoke({"session_id": session.id, "user_message": "How many registered tools are loaded?", "warnings": []})
    payload = result["final_response"]
    assert payload["request_type"] == "system_search"
    types = [m["type"] for m in payload["system_search"]["matches"]]
    assert "registry_count" in types


def test_session_isolation_and_limit():
    mgr = SessionManager(max_sessions=5)
    ids = [mgr.create().id for _ in range(5)]
    mgr.add_message(ids[0], ChatMessage(role="user", content="alpha"))
    other = mgr.get(ids[1])
    assert other.messages == []
    try:
        mgr.create()
        raise AssertionError("expected session cap")
    except SessionLimitError:
        pass


def test_spec_import_registers_paths():
    registry = ToolRegistry()
    spec = b"""
openapi: 3.0.0
info:
  title: Demo
paths:
  /widgets:
    get:
      summary: List widgets
      operationId: listWidgets
"""
    tools = registry.import_bytes(spec, filename="demo.yaml")
    assert len(tools) == 1
    assert tools[0].http_method == "GET"
    assert registry.count() == 1


def test_empty_retrieval_is_explicit():
    class EmptyRetriever:
        mode = "keyword"

        def search(self, query: str, top_k: int = 5) -> RetrievalResult:
            return RetrievalResult([], [], [], "keyword", 0.0, warning="Empty tool registry", total_tools=0)

    deps = _deps()
    deps.retriever = EmptyRetriever()  # type: ignore[assignment]
    session = deps.sessions.create()
    graph = build_graph(deps)
    result = graph.invoke({"session_id": session.id, "user_message": "Do something unknown", "warnings": []})
    assert result["final_response"]["recommended_apis"] == []
    assert "No matching registered API" in result["final_response"]["answer_summary"]


def test_html_to_plain_strips_spec_markup():
    from app.registry.text import html_to_plain

    raw = (
        "Creates a batch payout.<br/>You can make payouts to one or more recipients."
        "<blockquote><strong>Notes:</strong> <ul><li><p>If you specify a <code>sender_batch_id</code>.</p></li></ul></blockquote>"
    )
    plain = html_to_plain(raw)
    assert "<br" not in plain
    assert "Creates a batch payout." in plain
    assert "sender_batch_id" in plain


def test_advisor_pick_schema():
    parsed = AdvisorPick.model_validate({"tool_ids": "abc", "summary": "ok"})
    assert parsed.tool_ids == ["abc"]


def test_retrieval_agent_system_skips_hybrid():
    deps = _deps()
    session = deps.sessions.create()
    state = router_agent({"session_id": session.id, "user_message": "What tools are available for invoices?"}, deps)
    out = retrieval_agent(state, deps)
    assert out.get("system_search_result")
    assert out.get("retrieved_tool_ids") == []
