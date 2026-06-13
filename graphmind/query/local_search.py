from dataclasses import dataclass, field

import networkx as nx
import numpy as np

from ..utils import get_logger, truncate_to_tokens
from ..extraction.prompts import LOCAL_SEARCH_SYSTEM, LOCAL_SEARCH_USER_TEMPLATE

logger = get_logger(__name__)


@dataclass
class LocalSearchResult:
    answer: str
    entities_used: list[str] = field(default_factory=list)
    relationships_used: list[str] = field(default_factory=list)
    subgraph_size: int = 0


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


class LocalSearcher:
    def __init__(
        self,
        graph: nx.Graph,
        entities: list[dict],
        relationships: list[dict],
        embedding_records: list[dict],
        embedding_matrix: np.ndarray,
        embedder,
        llm,
        config,
    ):
        self.graph = graph
        self.entity_map = {e["entity_id"]: e for e in entities}
        self.relationships = relationships
        self.embedding_records = embedding_records
        self.embedding_matrix = embedding_matrix
        self.embedder = embedder
        self.llm = llm
        self.config = config

        self._ent_indices = [
            i for i, r in enumerate(embedding_records) if r["record_type"] == "entity"
        ]
        self._ent_matrix = embedding_matrix[self._ent_indices]

    def _find_seed_entities(self, query: str, k: int) -> list[str]:
        query_vec = self.embedder.embed_texts([query])[0]
        idx, _ = _cosine_top_k(query_vec, self._ent_matrix, k)
        return [
            self.embedding_records[self._ent_indices[i]]["record_id"]
            for i in idx
        ]

    def _expand_neighborhood(self, seed_ids: list[str], max_hops: int) -> set[str]:
        visited: set[str] = set()
        frontier = set(seed_ids) & set(self.graph.nodes())
        for _ in range(max_hops):
            if not frontier:
                break
            next_frontier: set[str] = set()
            for node in frontier:
                if node not in visited:
                    visited.add(node)
                    next_frontier.update(self.graph.neighbors(node))
            frontier = next_frontier - visited
        return visited | set(seed_ids)

    def _build_context(self, node_ids: set[str]) -> tuple[str, list[str], list[str]]:
        lines = ["=== Entities ==="]
        entity_names: list[str] = []
        for eid in node_ids:
            ent = self.entity_map.get(eid)
            if ent:
                lines.append(f"- {ent['name']} [{ent['entity_type']}]: {ent['description']}")
                entity_names.append(ent["name"])

        lines.append("\n=== Relationships ===")
        rel_lines: list[str] = []
        for rel in self.relationships:
            if rel["source_entity_id"] in node_ids and rel["target_entity_id"] in node_ids:
                src = self.entity_map.get(rel["source_entity_id"], {}).get("name", "?")
                tgt = self.entity_map.get(rel["target_entity_id"], {}).get("name", "?")
                line = f"- {src} {rel['relation_type']} {tgt}: {rel['description']}"
                lines.append(line)
                rel_lines.append(line)

        context = truncate_to_tokens("\n".join(lines), self.config.max_context_tokens)
        return context, entity_names, rel_lines

    def search(self, query: str) -> LocalSearchResult:
        seed_ids = self._find_seed_entities(query, self.config.local_search_top_k_entities)
        if not seed_ids:
            return LocalSearchResult(answer="No relevant entities found in the knowledge graph.")

        node_ids = self._expand_neighborhood(seed_ids, self.config.local_search_max_hops)
        context, entity_names, rel_lines = self._build_context(node_ids)

        answer = self.llm.complete(
            system=LOCAL_SEARCH_SYSTEM,
            user=LOCAL_SEARCH_USER_TEMPLATE.format(context=context, query=query),
            max_tokens=2048,
        )

        return LocalSearchResult(
            answer=answer,
            entities_used=entity_names,
            relationships_used=rel_lines,
            subgraph_size=len(node_ids),
        )
