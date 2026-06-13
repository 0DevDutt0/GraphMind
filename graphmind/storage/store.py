import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np


class IndexStore:
    def __init__(self, index_dir: Path):
        self.index_dir = Path(index_dir)
        self.index_dir.mkdir(parents=True, exist_ok=True)

    def _path(self, filename: str) -> Path:
        return self.index_dir / filename

    def _save_json(self, filename: str, data: Any) -> None:
        with open(self._path(filename), "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

    def _load_json(self, filename: str) -> Any:
        with open(self._path(filename), "r", encoding="utf-8") as f:
            return json.load(f)

    def _to_dicts(self, items: list) -> list[dict]:
        return [asdict(item) if hasattr(item, "__dataclass_fields__") else item for item in items]

    # --- Chunks ---
    def save_chunks(self, chunks: list) -> None:
        self._save_json("chunks.json", self._to_dicts(chunks))

    def load_chunks(self) -> list[dict]:
        return self._load_json("chunks.json")

    # --- Entities ---
    def save_entities(self, entities: list) -> None:
        self._save_json("entities.json", self._to_dicts(entities))

    def load_entities(self) -> list[dict]:
        return self._load_json("entities.json")

    # --- Relationships ---
    def save_relationships(self, relationships: list) -> None:
        self._save_json("relationships.json", self._to_dicts(relationships))

    def load_relationships(self) -> list[dict]:
        return self._load_json("relationships.json")

    # --- Graph ---
    def save_graph(self, graph: nx.Graph) -> None:
        data = nx.node_link_data(graph)
        self._save_json("graph.json", data)

    def load_graph(self) -> nx.Graph:
        data = self._load_json("graph.json")
        return nx.node_link_graph(data)

    # --- Communities ---
    def save_communities(self, communities: list) -> None:
        self._save_json("communities.json", self._to_dicts(communities))

    def load_communities(self) -> list[dict]:
        return self._load_json("communities.json")

    # --- Community Summaries ---
    def save_community_summaries(self, summaries: list) -> None:
        self._save_json("community_summaries.json", self._to_dicts(summaries))

    def load_community_summaries(self) -> list[dict]:
        return self._load_json("community_summaries.json")

    # --- Embeddings ---
    def save_embeddings(self, records: list, matrix: np.ndarray) -> None:
        np.save(self._path("embeddings.npy"), matrix.astype(np.float32))
        meta = [
            {
                "record_id": r.record_id,
                "record_type": r.record_type,
                "text": r.text,
            }
            for r in records
        ]
        self._save_json("embedding_meta.json", meta)

    def load_embeddings(self) -> tuple[list[dict], np.ndarray]:
        meta = self._load_json("embedding_meta.json")
        matrix = np.load(self._path("embeddings.npy"))
        return meta, matrix

    # --- Index existence check ---
    def index_exists(self) -> bool:
        required = [
            "chunks.json", "entities.json", "relationships.json",
            "graph.json", "communities.json", "community_summaries.json",
            "embeddings.npy", "embedding_meta.json",
        ]
        return all(self._path(f).exists() for f in required)
