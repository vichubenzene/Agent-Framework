from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT_DIR = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(ROOT_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen3:latest"
    ollama_temperature: float = 0.1
    ollama_num_ctx: int = 8192
    ollama_embedding_model: str = "qwen3-embedding:0.6b"

    max_chat_sessions: int = 5
    max_context_messages: int = 20
    max_agent_steps: int = 10

    semantic_top_k: int = 20
    keyword_top_k: int = 20
    final_top_k: int = 5
    max_top_k: int = 15
    rrf_k: int = 60

    max_session_traces: int = 100
    api_execution_enabled: bool = False

    backend_host: str = "127.0.0.1"
    backend_port: int = 8000
    frontend_origin: str = "http://localhost:5173"

    max_upload_bytes: int = 5 * 1024 * 1024
    knowledge_chunk_size: int = 900
    knowledge_chunk_overlap: int = 120
    embedding_batch_size: int = 32
    llm_json_repair_attempts: int = 0
    max_subqueries: int = 4
    retrieval_retry_limit: int = 2
    use_llm_advisor: bool = False

    data_dir: Path = Field(default_factory=lambda: ROOT_DIR / "data")

    @field_validator("api_execution_enabled", mode="before")
    @classmethod
    def reject_live_execution(cls, value: object) -> bool:
        if isinstance(value, str) and value.strip().lower() in {"1", "true", "yes", "on"}:
            raise ValueError(
                "API_EXECUTION_ENABLED is a reserved future capability. "
                "This version only recommends APIs and never executes financial operations."
            )
        return False


@lru_cache
def get_settings() -> Settings:
    return Settings()
