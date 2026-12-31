from __future__ import annotations

import io
import re
from dataclasses import dataclass
from threading import RLock
from typing import Any
from uuid import uuid4

import numpy as np
from pypdf import PdfReader
from rank_bm25 import BM25Okapi

from app.config import Settings
from app.embeddings.client import EmbeddingError, OllamaEmbeddingClient, l2_normalize
from app.retrieval.keyword import tokenize


@dataclass
class KnowledgeChunk:
    chunk_id: str
    document_name: str
    page: int | None
    text: str


class KnowledgeRAG:
    def __init__(self, embedder: OllamaEmbeddingClient, settings: Settings) -> None:
        self.embedder = embedder
        self.settings = settings
        self._lock = RLock()
        self.chunks: list[KnowledgeChunk] = []
        self._embeddings: np.ndarray | None = None
        self._bm25: BM25Okapi | None = None

    def import_bytes(self, payload: bytes, filename: str) -> int:
        text_pages = extract_pages(payload, filename)
        new_chunks: list[KnowledgeChunk] = []
        for page, text in text_pages:
            for piece in split_text(text, self.settings.knowledge_chunk_size, self.settings.knowledge_chunk_overlap):
                new_chunks.append(
                    KnowledgeChunk(chunk_id=str(uuid4()), document_name=filename, page=page, text=piece)
                )
        if not new_chunks:
            return 0
        with self._lock:
            self.chunks.extend(new_chunks)
            self._rebuild_locked()
        return len(new_chunks)

    def search(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        with self._lock:
            if not self.chunks:
                return []
            scores: dict[int, float] = {}
            if self._bm25:
                bm = self._bm25.get_scores(tokenize(query))
                for i, score in enumerate(bm):
                    scores[i] = scores.get(i, 0.0) + float(score)
            if self._embeddings is not None and self.embedder.available:
                try:
                    q = self.embedder.embed_query(query)
                    sim = self._embeddings @ l2_normalize(np.asarray(q, dtype=np.float32).reshape(-1))
                    for i, score in enumerate(sim):
                        scores[i] = scores.get(i, 0.0) + float(score)
                except EmbeddingError:
                    pass
            ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
            hits = [
                {
                    "chunk_id": self.chunks[i].chunk_id,
                    "document_name": self.chunks[i].document_name,
                    "page": self.chunks[i].page,
                    "excerpt": self.chunks[i].text[:500],
                    "score": score,
                }
                for i, score in ranked
            ]
            if any(h["score"] > 0 for h in hits):
                return [h for h in hits if h["score"] > 0]
            query_tokens = set(tokenize(query))
            lexical = []
            for chunk in self.chunks:
                overlap = len(query_tokens & set(tokenize(chunk.text)))
                if overlap:
                    lexical.append(
                        {
                            "chunk_id": chunk.chunk_id,
                            "document_name": chunk.document_name,
                            "page": chunk.page,
                            "excerpt": chunk.text[:500],
                            "score": float(overlap),
                        }
                    )
            lexical.sort(key=lambda item: item["score"], reverse=True)
            return lexical[:top_k]

    def documents(self) -> list[str]:
        with self._lock:
            return sorted({c.document_name for c in self.chunks})

    def _rebuild_locked(self) -> None:
        corpus = [tokenize(c.text) for c in self.chunks]
        self._bm25 = BM25Okapi(corpus) if corpus else None
        if self.embedder.available and self.chunks:
            try:
                self._embeddings = self.embedder.embed_texts([c.text for c in self.chunks])
            except EmbeddingError:
                self._embeddings = None
        else:
            self._embeddings = None


def extract_pages(payload: bytes, filename: str) -> list[tuple[int | None, str]]:
    if filename.lower().endswith(".pdf"):
        reader = PdfReader(io.BytesIO(payload))
        return [(i, page.extract_text() or "") for i, page in enumerate(reader.pages, start=1)]
    return [(None, payload.decode("utf-8", errors="replace"))]


def split_text(text: str, size: int, overlap: int) -> list[str]:
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    chunks = []
    start = 0
    while start < len(text):
        end = min(len(text), start + size)
        chunks.append(text[start:end])
        if end == len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks
