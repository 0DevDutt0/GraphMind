from dataclasses import dataclass

import numpy as np

from ..utils import get_logger

logger = get_logger(__name__)


@dataclass
class EmbeddingRecord:
    record_id: str
    record_type: str  # "entity" | "chunk" | "community"
    text: str


class Embedder:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model_name = model_name
        self._model = None

    def _load(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            logger.info(f"Loading embedding model: {self.model_name}")
            self._model = SentenceTransformer(self.model_name)

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        self._load()
        vectors = self._model.encode(texts, show_progress_bar=False, convert_to_numpy=True)
        return vectors.astype(np.float32)

    def embed_entities(self, entities: list) -> tuple[list[EmbeddingRecord], np.ndarray]:
        records = [
            EmbeddingRecord(
                record_id=e["entity_id"] if isinstance(e, dict) else e.entity_id,
                record_type="entity",
                text=(
                    f"{e['name'] if isinstance(e, dict) else e.name}: "
                    f"{e['description'] if isinstance(e, dict) else e.description}"
                ),
            )
            for e in entities
        ]
        matrix = self.embed_texts([r.text for r in records])
        return records, matrix

    def embed_communities(self, summaries: list) -> tuple[list[EmbeddingRecord], np.ndarray]:
        records = [
            EmbeddingRecord(
                record_id=s["community_id"] if isinstance(s, dict) else s.community_id,
                record_type="community",
                text=s["summary"] if isinstance(s, dict) else s.summary,
            )
            for s in summaries
        ]
        matrix = self.embed_texts([r.text for r in records])
        return records, matrix

    def embed_all(
        self,
        entities: list,
        summaries: list,
    ) -> tuple[list[EmbeddingRecord], np.ndarray]:
        ent_records, ent_matrix = self.embed_entities(entities)
        comm_records, comm_matrix = self.embed_communities(summaries)

        all_records = ent_records + comm_records
        all_matrix = np.vstack([ent_matrix, comm_matrix]).astype(np.float32)

        logger.info(f"Embeddings: {all_matrix.shape[0]} records, dim={all_matrix.shape[1]}")
        return all_records, all_matrix
