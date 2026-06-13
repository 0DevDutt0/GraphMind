from dataclasses import dataclass, field

from .detector import Community
from ..extraction.extractor import Entity, Relationship
from ..utils import get_logger
from ..extraction.prompts import SUMMARY_SYSTEM_PROMPT, SUMMARY_USER_TEMPLATE

logger = get_logger(__name__)


@dataclass
class CommunitySummary:
    community_id: str
    summary: str
    key_entities: list[str] = field(default_factory=list)
    key_relationships: list[str] = field(default_factory=list)
    importance_score: float = 0.0


def _build_community_context(
    community: Community,
    entity_map: dict[str, Entity],
    rel_map: dict[frozenset, list[Relationship]],
) -> str:
    lines = [f"Community ID: {community.community_id}", f"Entities ({len(community.entity_ids)}):"]
    for eid in community.entity_ids:
        ent = entity_map.get(eid)
        if ent:
            lines.append(f"  - {ent.name} [{ent.entity_type}]: {ent.description}")

    entity_id_set = set(community.entity_ids)
    relevant_rels: list[Relationship] = []
    for key, rels in rel_map.items():
        if key <= entity_id_set:
            relevant_rels.extend(rels)

    if relevant_rels:
        lines.append(f"\nRelationships ({len(relevant_rels)}):")
        for rel in relevant_rels[:30]:
            src = entity_map.get(rel.source_entity_id)
            tgt = entity_map.get(rel.target_entity_id)
            if src and tgt:
                lines.append(
                    f"  - {src.name} {rel.relation_type} {tgt.name} "
                    f"(weight: {rel.weight:.1f}): {rel.description}"
                )

    return "\n".join(lines)


def _importance_score(community: Community, graph_node_count: int) -> float:
    if graph_node_count == 0:
        return 0.0
    return min(1.0, len(community.entity_ids) / max(1, graph_node_count * 0.1))


class CommunitySummarizer:
    def __init__(self, llm, config):
        self.llm = llm
        self.config = config

    def summarize(
        self,
        community: Community,
        entities: list[Entity],
        relationships: list[Relationship],
    ) -> CommunitySummary:
        entity_map = {e.entity_id: e for e in entities}
        rel_map: dict[frozenset, list[Relationship]] = {}
        for rel in relationships:
            key = frozenset([rel.source_entity_id, rel.target_entity_id])
            rel_map.setdefault(key, []).append(rel)

        context = _build_community_context(community, entity_map, rel_map)
        summary_text = self.llm.complete(
            system=SUMMARY_SYSTEM_PROMPT,
            user=SUMMARY_USER_TEMPLATE.format(community_context=context),
            max_tokens=1024,
        )

        entity_id_set = set(community.entity_ids)
        key_rels = [
            f"{entity_map[r.source_entity_id].name} {r.relation_type} {entity_map[r.target_entity_id].name}"
            for key, rels in rel_map.items()
            if key <= entity_id_set
            for r in rels[:3]
            if r.source_entity_id in entity_map and r.target_entity_id in entity_map
        ][:10]

        return CommunitySummary(
            community_id=community.community_id,
            summary=summary_text,
            key_entities=community.entity_names[:10],
            key_relationships=key_rels,
            importance_score=_importance_score(community, len(entities)),
        )

    def summarize_all(
        self,
        communities: list[Community],
        entities: list[Entity],
        relationships: list[Relationship],
    ) -> list[CommunitySummary]:
        summaries: list[CommunitySummary] = []
        for i, community in enumerate(communities, 1):
            logger.info(f"  community {i}/{len(communities)} ({community.community_id})")
            try:
                summaries.append(self.summarize(community, entities, relationships))
            except Exception as e:
                logger.error(f"  Failed {community.community_id}: {e}")
        return summaries
