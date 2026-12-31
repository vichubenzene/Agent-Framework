from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

from app.config import Settings
from app.embeddings.client import EmbeddingError, OllamaEmbeddingClient
from app.registry.models import ApiTool
from app.registry.registry import ToolRegistry
from app.retrieval.keyword import BM25Index
from app.retrieval.semantic import SemanticIndex


@dataclass
class Candidate:
    tool_id: str
    rrf_score: float
    semantic_rank: int | None = None
    keyword_rank: int | None = None
    semantic_score: float | None = None
    keyword_score: float | None = None
    exact_boost: float = 0.0


@dataclass
class RetrievalResult:
    candidates: list[Candidate]
    semantic_ids: list[str]
    keyword_ids: list[str]
    mode: str
    latency_ms: float
    embedding_latency_ms: float = 0.0
    warning: str | None = None
    total_tools: int = 0


class HybridRetriever:
    def __init__(self, registry: ToolRegistry, embedder: OllamaEmbeddingClient, settings: Settings) -> None:
        self.registry = registry
        self.embedder = embedder
        self.settings = settings
        self.mode = "keyword"
        self._tools: list[ApiTool] = []
        self._bm25 = BM25Index([])
        self._semantic = SemanticIndex([], None)
        self._warning: str | None = None

    def rebuild(self) -> None:
        self._tools = self.registry.list_tools()
        self._bm25 = BM25Index(self._tools)
        self._warning = None
        self.mode = "keyword"
        if not self._tools:
            self._semantic = SemanticIndex([], None)
            return
        if not self.embedder.available:
            self._semantic = SemanticIndex(self._tools, None)
            self._warning = "Local embeddings unavailable; using BM25 keyword retrieval only."
            return
        try:
            texts = [tool.searchable_text() for tool in self._tools]
            embeddings = self.embedder.embed_texts(texts)
            self._semantic = SemanticIndex(self._tools, embeddings)
            self.mode = "hybrid"
        except EmbeddingError as exc:
            self._semantic = SemanticIndex(self._tools, None)
            self.mode = "keyword"
            self._warning = f"Local embedding model unavailable ({exc}). Degraded to BM25 keyword retrieval."

    def search(
        self,
        query: str,
        *,
        http_method: str | None = None,
        service: str | None = None,
        category: str | None = None,
        top_k: int | None = None,
        query_vector=None,
    ) -> RetrievalResult:
        started = perf_counter()
        embed_ms = 0.0
        tools = {t.tool_id: t for t in self._tools}
        if not tools:
            return RetrievalResult([], [], [], self.mode, 0.0, warning="Empty tool registry", total_tools=0)

        semantic_ranked: list[tuple[str, float]] = []
        keyword_ranked = self._bm25.search(query, self.settings.keyword_top_k)
        warning = self._warning
        mode = self.mode
        if self._semantic.ready:
            try:
                t0 = perf_counter()
                vector = query_vector if query_vector is not None else self.embedder.embed_query(query)
                embed_ms = (perf_counter() - t0) * 1000
                semantic_ranked = self._semantic.search(vector, self.settings.semantic_top_k)
            except EmbeddingError as exc:
                warning = f"Query embedding failed ({exc}). Degraded to BM25 keyword retrieval."
                mode = "keyword"
        elif self.embedder.available:
            warning = warning or "Semantic index not ready; using BM25."
            mode = "keyword"

        fused = reciprocal_rank_fusion(semantic_ranked, keyword_ranked, k=self.settings.rrf_k)
        exact_matches = exact_and_alias_matches(query, list(tools.values()))
        for tool_id, boost in exact_matches.items():
            if tool_id not in fused:
                fused[tool_id] = Candidate(tool_id=tool_id, rrf_score=0.0)
            fused[tool_id].exact_boost += boost
            fused[tool_id].rrf_score += boost

        candidates = list(fused.values())
        if http_method:
            method = http_method.upper()
            candidates = [c for c in candidates if tools[c.tool_id].http_method == method] or candidates
        if service:
            svc = service.lower()
            filtered = [c for c in candidates if svc in tools[c.tool_id].service.lower()]
            if filtered:
                candidates = filtered
        if category:
            cat = category.lower()
            filtered = [c for c in candidates if cat in tools[c.tool_id].category.lower()]
            if filtered:
                candidates = filtered

        candidates.sort(key=lambda c: c.rrf_score, reverse=True)
        limit = min(top_k or self.settings.final_top_k, self.settings.max_top_k)
        selected = candidates[:limit]
        return RetrievalResult(
            candidates=selected,
            semantic_ids=[tid for tid, _ in semantic_ranked],
            keyword_ids=[tid for tid, _ in keyword_ranked],
            mode=mode,
            latency_ms=(perf_counter() - started) * 1000,
            embedding_latency_ms=embed_ms,
            warning=warning,
            total_tools=len(tools),
        )


def reciprocal_rank_fusion(
    semantic: list[tuple[str, float]],
    keyword: list[tuple[str, float]],
    k: int = 60,
) -> dict[str, Candidate]:
    merged: dict[str, Candidate] = {}
    for rank, (tool_id, score) in enumerate(semantic, start=1):
        item = merged.setdefault(tool_id, Candidate(tool_id=tool_id, rrf_score=0.0))
        item.semantic_rank = rank
        item.semantic_score = score
        item.rrf_score += 1.0 / (k + rank)
    for rank, (tool_id, score) in enumerate(keyword, start=1):
        item = merged.setdefault(tool_id, Candidate(tool_id=tool_id, rrf_score=0.0))
        item.keyword_rank = rank
        item.keyword_score = score
        item.rrf_score += 1.0 / (k + rank)
    return merged


def exact_and_alias_matches(query: str, tools: list[ApiTool]) -> dict[str, float]:
    q = query.lower()
    boosts: dict[str, float] = {}
    for tool in tools:
        names = {tool.tool_id.lower(), tool.name.lower(), *{a.lower() for a in tool.aliases}}
        if any(name and name in q for name in names):
            boosts[tool.tool_id] = 0.35
        elif tool.http_method.lower() in q and tool.endpoint.lower() in q:
            boosts[tool.tool_id] = 0.2
    return boosts
