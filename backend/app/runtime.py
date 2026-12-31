from __future__ import annotations

from typing import Any

from app.agent.graph import build_graph
from app.agent.nodes import AgentDependencies
from app.config import Settings, get_settings
from app.embeddings.client import OllamaEmbeddingClient
from app.llm.ollama_client import OllamaClient
from app.observability.traces import InMemoryObservability
from app.registry.registry import ToolRegistry
from app.retrieval.hybrid import HybridRetriever
from app.sessions.manager import SessionManager
from app.tools.knowledge_rag import KnowledgeRAG


class AppRuntime:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.registry = ToolRegistry()
        self.embedder = OllamaEmbeddingClient(self.settings)
        self.retriever = HybridRetriever(self.registry, self.embedder, self.settings)
        self.llm = OllamaClient(self.settings)
        self.sessions = SessionManager(
            max_sessions=self.settings.max_chat_sessions,
            max_traces=self.settings.max_session_traces,
        )
        self.knowledge = KnowledgeRAG(self.embedder, self.settings)
        self.observability = InMemoryObservability(maxlen=self.settings.max_session_traces)
        self.ollama_status: dict[str, Any] = {}
        self.graph = None

    def boot(self, verify_ollama: bool = True) -> None:
        self._load_bundled_specs()
        self._load_bundled_knowledge()
        self.retriever.rebuild()
        deps = AgentDependencies(
            llm=self.llm,
            retriever=self.retriever,
            registry=self.registry,
            sessions=self.sessions,
            knowledge=self.knowledge,
            settings=self.settings,
            config_public=self.public_config(),
        )
        self.graph = build_graph(deps)
        if verify_ollama:
            self.ollama_status = self.llm.health()
            embed_health = self.embedder.health()
            self.ollama_status["embedding"] = embed_health
            if not embed_health.get("model_installed"):
                self.retriever.mode = "keyword"
        else:
            self.ollama_status = {"reachable": False, "skipped": True}

    def _load_bundled_specs(self) -> None:
        spec_root = self.settings.data_dir / "api_specs"
        if not spec_root.exists():
            return
        for path in sorted(spec_root.rglob("*")):
            if path.suffix.lower() not in {".json", ".yaml", ".yml"}:
                continue
            if path.name.lower().startswith("source"):
                continue
            try:
                self.registry.import_bytes(path.read_bytes(), filename=str(path.relative_to(self.settings.data_dir)))
            except Exception:
                continue

    def _load_bundled_knowledge(self) -> None:
        knowledge_dir = self.settings.data_dir / "knowledge"
        if not knowledge_dir.exists():
            return
        for path in sorted(knowledge_dir.rglob("*")):
            if path.suffix.lower() not in {".md", ".txt", ".pdf"}:
                continue
            try:
                self.knowledge.import_bytes(path.read_bytes(), path.name)
            except Exception:
                continue

    def public_config(self) -> dict[str, Any]:
        s = self.settings
        return {
            "ollama_model": s.ollama_model,
            "ollama_base_url": s.ollama_base_url,
            "ollama_embedding_model": s.ollama_embedding_model,
            "max_chat_sessions": s.max_chat_sessions,
            "max_context_messages": s.max_context_messages,
            "semantic_top_k": s.semantic_top_k,
            "keyword_top_k": s.keyword_top_k,
            "final_top_k": s.final_top_k,
            "max_top_k": s.max_top_k,
            "rrf_k": s.rrf_k,
            "api_execution_enabled": False,
            "embeddings_configured": self.embedder.available,
            "retrieval_mode": self.retriever.mode,
        }


runtime = AppRuntime()
