from __future__ import annotations

from app.agent.graph import build_graph
from app.agent.nodes import AgentDependencies, advisor_agent, router_agent
from app.agent.state import AgentState
from app.config import Settings
from app.llm.schemas import AdvisorPick
from app.registry.models import ApiTool
from app.registry.registry import ToolRegistry
from app.retrieval.hybrid import Candidate, RetrievalResult
from app.sessions.manager import SessionManager


class _FakeRetriever:
    mode = "keyword"

    def search(self, query: str, top_k: int = 5) -> RetrievalResult:
        return RetrievalResult(
            candidates=[Candidate(tool_id="paypal.invoices.create", rrf_score=1.2)],
            semantic_ids=[],
            keyword_ids=["paypal.invoices.create"],
            mode="keyword",
            latency_ms=1.0,
            total_tools=1,
        )


class _FakeLLM:
    def generate_json(self, *args, **kwargs):
        raise AssertionError("LLM should not run when use_llm_advisor is false")


class _FakeKnowledge:
    def documents(self):
        return []


def _deps() -> AgentDependencies:
    registry = ToolRegistry()
    registry.add_tools(
        [
            ApiTool(
                tool_id="paypal.invoices.create",
                name="Create Invoice",
                service="paypal",
                category="invoicing",
                description="Create a PayPal draft invoice",
                http_method="POST",
                endpoint="/v2/invoicing/invoices",
            )
        ]
    )
    settings = Settings(use_llm_advisor=False)
    return AgentDependencies(
        llm=_FakeLLM(),  # type: ignore[arg-type]
        retriever=_FakeRetriever(),  # type: ignore[arg-type]
        registry=registry,
        sessions=SessionManager(),
        knowledge=_FakeKnowledge(),  # type: ignore[arg-type]
        settings=settings,
        config_public={"retrieval_mode": "keyword"},
    )


def test_router_sends_api_questions_to_recommend():
    deps = _deps()
    out = router_agent({"user_message": "Recommend the PayPal API to create a draft invoice"}, deps)
    assert out["route"] == "recommend"


def test_router_sends_status_questions_to_system():
    deps = _deps()
    out = router_agent({"user_message": "How many registered tools are loaded?"}, deps)
    assert out["route"] == "system"


def test_advisor_uses_retrieval_ranking_without_llm():
    deps = _deps()
    session = deps.sessions.create()
    state: AgentState = {
        "session_id": session.id,
        "user_message": "create a draft invoice",
        "route": "recommend",
        "retrieved_tool_ids": ["paypal.invoices.create"],
        "ranking_scores": {"paypal.invoices.create": 1.2},
        "warnings": [],
    }
    out = advisor_agent(state, deps)
    recs = out["final_response"]["recommended_apis"]
    assert len(recs) == 1
    assert recs[0]["tool_id"] == "paypal.invoices.create"
    assert recs[0]["execution"] == "not_executed"
    assert out["final_response"]["agents"] == ["router", "retriever", "advisor"]


def test_graph_returns_a_recommendation():
    deps = _deps()
    session = deps.sessions.create()
    graph = build_graph(deps)
    result = graph.invoke(
        {
            "session_id": session.id,
            "user_message": "Recommend the PayPal API to create a draft invoice",
            "warnings": [],
        }
    )
    recs = result["final_response"]["recommended_apis"]
    assert recs[0]["http_method"] == "POST"
    assert "invoice" in recs[0]["endpoint"]


def test_html_to_plain_strips_spec_markup():
    from app.registry.text import html_to_plain

    raw = (
        "Creates a batch payout.<br/>You can make payouts to one or more recipients."
        "<blockquote><strong>Notes:</strong> <ul><li><p>PayPal does not process "
        "duplicate payouts. If you specify a <code>sender_batch_id</code>.</p></li></ul></blockquote>"
    )
    plain = html_to_plain(raw)
    assert "<br" not in plain
    assert "<blockquote" not in plain
    assert "<code>" not in plain
    assert "Creates a batch payout." in plain
    assert "sender_batch_id" in plain
    assert "• " in plain


def test_advisor_pick_schema():
    parsed = AdvisorPick.model_validate({"tool_ids": "abc", "summary": "ok"})
    assert parsed.tool_ids == ["abc"]
