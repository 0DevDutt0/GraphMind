from dataclasses import dataclass, field

import numpy as np

from ..utils import get_logger, truncate_to_tokens
from ..extraction.prompts import GLOBAL_SEARCH_SYSTEM, GLOBAL_SEARCH_USER_TEMPLATE

logger = get_logger(__name__)


@dataclass
class GlobalSearchResult:
    answer: str
    communities_used: list[str] = field(default_factory=list)
    num_communities_ranked: int = 0


def _cosine_top_k(
    query_vec: np.ndarray,
    matrix: np.ndarray,
    k: int,
) -> tuple[np.ndarray, np.ndarray]:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    normed = matrix / (norms + 1e-10)
    qnorm = query_vec / (np.linalg.norm(query_vec) + 1e-10)
    scores = normed @ qnorm
    top_k = min(k, len(scores))
    idx = np.argpartition(scores, -top_k)[-top_k:]
    idx = idx[np.argsort(scores[idx])[::-1]]
    return idx, scores[idx]


class GlobalSearcher:
    def __init__(
        self,
        community_summaries: list[dict],
        embedding_records: list[dict],
        embedding_matrix: np.ndarray,
        embedder,
        llm,
        config,
    ):
        self.community_summaries = {s["community_id"]: s for s in community_summaries}
        self.embedding_records = embedding_records
        self.embedding_matrix = embedding_matrix
        self.embedder = embedder
        self.llm = llm
        self.config = config

        self._comm_indices = [
            i for i, r in enumerate(embedding_records) if r["record_type"] == "community"
        ]
        self._comm_matrix = embedding_matrix[self._comm_indices]

    def _rank_communities(self, query: str, k: int) -> list[dict]:
        if not self._comm_indices:
            return []
        query_vec = self.embedder.embed_texts([query])[0]
        idx, scores = _cosine_top_k(query_vec, self._comm_matrix, k)
        ranked: list[dict] = []
        for i, score in zip(idx, scores):
            record = self.embedding_records[self._comm_indices[i]]
            summary = self.community_summaries.get(record["record_id"])
            if summary:
                ranked.append({**summary, "_score": float(score)})
        return ranked

    def _build_context(self, ranked: list[dict]) -> str:
        parts: list[str] = []
        for i, s in enumerate(ranked, 1):
            parts.append(
                f"[Community {i}: {s['community_id']}]\n"
                f"Key entities: {', '.join(s.get('key_entities', []))}\n"
                f"{s['summary']}"
            )
        return truncate_to_tokens("\n\n---\n\n".join(parts), self.config.max_context_tokens)

    def search(self, query: str) -> GlobalSearchResult:
        ranked = self._rank_communities(query, self.config.global_search_top_k_communities)
        if not ranked:
            return GlobalSearchResult(
                answer="No community summaries available. Run indexing first."
            )

        context = self._build_context(ranked)
        answer = self.llm.complete(
            system=GLOBAL_SEARCH_SYSTEM,
            user=GLOBAL_SEARCH_USER_TEMPLATE.format(community_summaries=context, query=query),
            max_tokens=2048,
        )

        return GlobalSearchResult(
            answer=answer,
            communities_used=[s["community_id"] for s in ranked],
            num_communities_ranked=len(ranked),
        )
