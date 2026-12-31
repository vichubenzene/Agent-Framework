from __future__ import annotations

import time
from typing import Sequence

import httpx
import numpy as np

from app.config import Settings
from app.embeddings.sanitize import sanitize_for_embedding


class EmbeddingError(RuntimeError):
    pass


class OllamaEmbeddingClient:
    """Local embeddings via Ollama. No cloud embedding provider is used."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self.available = True
        self._timeout = httpx.Timeout(120.0, connect=5.0)

    def health(self) -> dict:
        try:
            with httpx.Client(timeout=httpx.Timeout(5.0, connect=3.0)) as client:
                tags = client.get(f"{self._settings.ollama_base_url.rstrip('/')}/api/tags")
                tags.raise_for_status()
                models = [m.get("name") for m in (tags.json().get("models") or [])]
                installed = any(_model_matches(m, self._settings.ollama_embedding_model) for m in models)
                return {
                    "reachable": True,
                    "model": self._settings.ollama_embedding_model,
                    "model_installed": installed,
                    "models": models,
                }
        except Exception as exc:
            return {
                "reachable": False,
                "model": self._settings.ollama_embedding_model,
                "model_installed": False,
                "error": str(exc),
            }

    def embed_texts(self, texts: Sequence[str], retries: int = 3) -> np.ndarray:
        if not self.available:
            raise EmbeddingError("Ollama embedding client is disabled")
        if not texts:
            return np.zeros((0, 1024), dtype=np.float32)
        sanitized = [sanitize_for_embedding(t or " ") or " " for t in texts]
        vectors: list[list[float]] = []
        batch_size = max(1, self._settings.embedding_batch_size)
        for start in range(0, len(sanitized), batch_size):
            batch = sanitized[start : start + batch_size]
            vectors.extend(self._embed_batch(batch, retries=retries))
        return l2_normalize(np.asarray(vectors, dtype=np.float32))

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed_texts([text])[0]

    def _embed_batch(self, batch: list[str], retries: int) -> list[list[float]]:
        url = f"{self._settings.ollama_base_url.rstrip('/')}/api/embed"
        last_error: Exception | None = None
        delay = 0.4
        for attempt in range(retries):
            try:
                with httpx.Client(timeout=self._timeout) as client:
                    response = client.post(
                        url,
                        json={"model": self._settings.ollama_embedding_model, "input": batch},
                    )
                    response.raise_for_status()
                    payload = response.json()
                embeddings = payload.get("embeddings")
                if not embeddings:
                    raise EmbeddingError("Ollama returned no embeddings")
                if len(embeddings) != len(batch):
                    raise EmbeddingError("Ollama embedding batch size mismatch")
                return embeddings
            except (httpx.HTTPError, EmbeddingError, TimeoutError, ValueError) as exc:
                last_error = exc
                if attempt == retries - 1:
                    break
                time.sleep(delay)
                delay *= 2
        raise EmbeddingError(
            "Local Ollama embeddings failed for "
            f"{self._settings.ollama_embedding_model}. "
            "Run `ollama pull qwen3-embedding:0.6b` and ensure Ollama is running. "
            f"Details: {last_error}"
        ) from last_error


def _model_matches(installed: str | None, configured: str) -> bool:
    if not installed:
        return False
    if installed == configured:
        return True
    return str(installed).split(":")[0] == configured.split(":")[0]


def l2_normalize(matrix: np.ndarray) -> np.ndarray:
    if matrix.size == 0:
        return matrix
    if matrix.ndim == 1:
        norm = np.linalg.norm(matrix)
        if norm == 0:
            return matrix
        return matrix / norm
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms
