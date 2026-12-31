from __future__ import annotations

from app.config import Settings
from app.embeddings.client import OllamaEmbeddingClient


def test_settings_use_qwen_embedding_model():
    s = Settings()
    assert s.ollama_embedding_model == "qwen3-embedding:0.6b"
    assert not hasattr(s, "openai_api_key") or not getattr(s, "openai_api_key", "")


def test_embedder_client_has_no_openai_sdk():
    import app.embeddings.client as mod

    assert "openai" not in mod.__dict__


def test_advisor_pick_accepts_a_single_tool_id():
    from app.llm.schemas import AdvisorPick

    parsed = AdvisorPick.model_validate({"tool_ids": "paypal.invoices.create"})
    assert parsed.tool_ids == ["paypal.invoices.create"]
