import uuid
from dataclasses import dataclass, field

from ..ingestion.chunker import Chunk
from ..utils import get_logger
from .prompts import (
    EXTRACTION_SYSTEM_PROMPT,
    EXTRACTION_USER_TEMPLATE,
)

logger = get_logger(__name__)


@dataclass
class Entity:
    entity_id: str
    name: str
    entity_type: str
    description: str
    source_chunk_ids: list[str] = field(default_factory=list)


@dataclass
class Relationship:
    rel_id: str
    source_entity_id: str
    target_entity_id: str
    relation_type: str
    description: str
    weight: float = 1.0
    source_chunk_ids: list[str] = field(default_factory=list)


class EntityExtractor:
    def __init__(self, llm, config):
        self.llm = llm
        self.config = config

    def extract_from_chunk(self, chunk: Chunk) -> tuple[list[Entity], list[Relationship]]:
        raw = self.llm.extract(
            system=EXTRACTION_SYSTEM_PROMPT,
            user=EXTRACTION_USER_TEMPLATE.format(
                chunk_text=chunk.text,
                entity_types=", ".join(self.config.entity_types),
            ),
        )
        return self._parse(raw, chunk.chunk_id)

    def _parse(self, data: dict, chunk_id: str) -> tuple[list[Entity], list[Relationship]]:
        name_to_id: dict[str, str] = {}
        entities: list[Entity] = []

        for e in data.get("entities", []):
            name = e.get("name", "").strip()
            if not name:
                continue
            eid = str(uuid.uuid4())
            name_to_id[name.lower()] = eid
            entities.append(Entity(
                entity_id=eid,
                name=name,
                entity_type=e.get("entity_type", "CONCEPT"),
                description=e.get("description", ""),
                source_chunk_ids=[chunk_id],
            ))

        relationships: list[Relationship] = []
        for r in data.get("relationships", []):
            src_id = name_to_id.get(r.get("source_entity", "").strip().lower())
            tgt_id = name_to_id.get(r.get("target_entity", "").strip().lower())
            if not src_id or not tgt_id:
                continue
            relationships.append(Relationship(
                rel_id=str(uuid.uuid4()),
                source_entity_id=src_id,
                target_entity_id=tgt_id,
                relation_type=r.get("relation_type", "RELATED_TO").upper(),
                description=r.get("description", ""),
                weight=float(r.get("weight", 1.0)),
                source_chunk_ids=[chunk_id],
            ))

        return entities, relationships

    def extract_all(
        self, chunks: list[Chunk]
    ) -> tuple[list[Entity], list[Relationship]]:
        all_entities: list[Entity] = []
        all_relationships: list[Relationship] = []

        for i, chunk in enumerate(chunks, 1):
            logger.info(f"  chunk {i}/{len(chunks)} ({chunk.chunk_id})")
            try:
                entities, relationships = self.extract_from_chunk(chunk)
                all_entities.extend(entities)
                all_relationships.extend(relationships)
            except Exception as e:
                logger.error(f"  Failed chunk {chunk.chunk_id}: {e}")

        logger.info(
            f"Extraction complete: {len(all_entities)} entities, "
            f"{len(all_relationships)} relationships"
        )
        return all_entities, all_relationships
