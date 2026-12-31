from __future__ import annotations

import re

from rank_bm25 import BM25Okapi

from app.registry.models import ApiTool

_TOKEN = re.compile(r"[a-z0-9_]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


class BM25Index:
    def __init__(self, tools: list[ApiTool]) -> None:
        self._tools = tools
        self._corpus = [tokenize(tool.searchable_text()) for tool in tools]
        self._bm25 = BM25Okapi(self._corpus) if tools else None

    def search(self, query: str, top_k: int) -> list[tuple[str, float]]:
        if not self._bm25 or not query.strip():
            return []
        scores = self._bm25.get_scores(tokenize(query))
        ranked = sorted(enumerate(scores), key=lambda item: item[1], reverse=True)[:top_k]
        out = [(self._tools[i].tool_id, float(score)) for i, score in ranked if score > 0]
        if out:
            return out
        q = set(tokenize(query))
        fallback = []
        for tool in self._tools:
            tokens = set(tokenize(tool.searchable_text()))
            overlap = len(q & tokens)
            if overlap:
                fallback.append((tool.tool_id, float(overlap)))
        fallback.sort(key=lambda item: item[1], reverse=True)
        return fallback[:top_k]
