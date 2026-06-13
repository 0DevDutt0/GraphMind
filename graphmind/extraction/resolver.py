import re
import uuid

from rapidfuzz import fuzz, process

from .extractor import Entity, Relationship
from ..utils import get_logger

logger = get_logger(__name__)

_STRIP_TITLES = re.compile(
    r"\b(dr|mr|mrs|ms|prof|sir|dame|lord|inc|corp|ltd|llc|co|the)\b\.?",
    re.IGNORECASE,
)


def _canonical(name: str) -> str:
    name = name.lower()
    name = _STRIP_TITLES.sub("", name)
    name = re.sub(r"[^\w\s]", "", name)
    return " ".join(name.split())


def resolve_entities(
    entities: list[Entity],
    relationships: list[Relationship],
) -> tuple[list[Entity], list[Relationship], dict[str, str]]:
    """
    Deduplicate entities using exact canonical matching then fuzzy matching.
    Returns (deduplicated_entities, updated_relationships, id_map).
    id_map: {old_entity_id -> canonical_entity_id}
    """
    id_map: dict[str, str] = {}  # old_id -> canonical_id

    # Group by entity_type to reduce false merges
    by_type: dict[str, list[Entity]] = {}
    for ent in entities:
        by_type.setdefault(ent.entity_type, []).append(ent)

    canonical_entities: list[Entity] = []

    for etype, group in by_type.items():
        # Map canonical_form -> representative Entity
        canon_to_ent: dict[str, Entity] = {}

        for ent in group:
            canon = _canonical(ent.name)
            if canon in canon_to_ent:
                # Exact canonical match — merge into representative
                rep = canon_to_ent[canon]
                id_map[ent.entity_id] = rep.entity_id
                rep.source_chunk_ids = list(set(rep.source_chunk_ids + ent.source_chunk_ids))
                # Keep longer description
                if len(ent.description) > len(rep.description):
                    rep.description = ent.description
                    rep.name = ent.name
            else:
                canon_to_ent[canon] = ent
                id_map[ent.entity_id] = ent.entity_id  # maps to itself initially

        # Fuzzy pass over remaining representatives
        reps = list(canon_to_ent.values())
        merged: set[str] = set()

        for i, ent_a in enumerate(reps):
            if ent_a.entity_id in merged:
                continue
            canon_a = _canonical(ent_a.name)

            for ent_b in reps[i + 1:]:
                if ent_b.entity_id in merged:
                    continue
                canon_b = _canonical(ent_b.name)
                score = fuzz.token_sort_ratio(canon_a, canon_b)
                if score >= 90:
                    # Merge b into a
                    id_map[ent_b.entity_id] = ent_a.entity_id
                    ent_a.source_chunk_ids = list(
                        set(ent_a.source_chunk_ids + ent_b.source_chunk_ids)
                    )
                    if len(ent_b.description) > len(ent_a.description):
                        ent_a.description = ent_b.description
                    merged.add(ent_b.entity_id)

        canonical_entities.extend(e for e in reps if e.entity_id not in merged)

    # Propagate chains: if A→B and B→C, then A→C
    def resolve_id(eid: str) -> str:
        seen = set()
        while id_map.get(eid, eid) != eid and eid not in seen:
            seen.add(eid)
            eid = id_map.get(eid, eid)
        return eid

    final_id_map = {old: resolve_id(old) for old in id_map}

    # Remap relationship entity IDs
    updated_rels: list[Relationship] = []
    for rel in relationships:
        src = final_id_map.get(rel.source_entity_id, rel.source_entity_id)
        tgt = final_id_map.get(rel.target_entity_id, rel.target_entity_id)
        if src == tgt:
            continue  # self-loop after merge — drop
        updated_rels.append(Relationship(
            rel_id=rel.rel_id,
            source_entity_id=src,
            target_entity_id=tgt,
            relation_type=rel.relation_type,
            description=rel.description,
            weight=rel.weight,
            source_chunk_ids=rel.source_chunk_ids,
        ))

    logger.info(
        f"Entity resolution: {len(entities)} → {len(canonical_entities)} entities"
    )
    return canonical_entities, updated_rels, final_id_map
