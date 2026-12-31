from __future__ import annotations

import numpy as np

from app.embeddings.client import l2_normalize
from app.registry.models import ApiTool


class SemanticIndex:
    def __init__(self, tools: list[ApiTool], embeddings: np.ndarray | None) -> None:
        self._tools = tools
        self._embeddings = embeddings
        if embeddings is not None and embeddings.size:
            self._embeddings = l2_normalize(embeddings.astype(np.float32))

    @property
    def ready(self) -> bool:
        return self._embeddings is not None and len(self._tools) == len(self._embeddings)

    def search(self, query_vector: np.ndarray, top_k: int) -> list[tuple[str, float]]:
        if not self.ready or query_vector is None:
            return []
        q = l2_normalize(np.asarray(query_vector, dtype=np.float32).reshape(-1))
        scores = self._embeddings @ q
        k = min(top_k, len(scores))
        if k <= 0:
            return []
        idx = np.argpartition(scores, -k)[-k:]
        idx = idx[np.argsort(scores[idx])[::-1]]
        return [(self._tools[i].tool_id, float(scores[i])) for i in idx]
