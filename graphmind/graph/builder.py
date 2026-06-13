import networkx as nx

from ..extraction.extractor import Entity, Relationship
from ..utils import get_logger

logger = get_logger(__name__)


def build_graph(
    entities: list[Entity],
    relationships: list[Relationship],
) -> nx.Graph:
    G = nx.Graph()

    for ent in entities:
        G.add_node(
            ent.entity_id,
            name=ent.name,
            entity_type=ent.entity_type,
            description=ent.description,
        )

    for rel in relationships:
        if not G.has_node(rel.source_entity_id) or not G.has_node(rel.target_entity_id):
            continue
        if G.has_edge(rel.source_entity_id, rel.target_entity_id):
            # Accumulate weight for repeated edges
            G[rel.source_entity_id][rel.target_entity_id]["weight"] += rel.weight
        else:
            G.add_edge(
                rel.source_entity_id,
                rel.target_entity_id,
                relation_type=rel.relation_type,
                description=rel.description,
                weight=rel.weight,
            )

    logger.info(f"Graph built: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
    return G


def graph_to_node_link(graph: nx.Graph) -> dict:
    return nx.node_link_data(graph)


def graph_from_node_link(data: dict) -> nx.Graph:
    return nx.node_link_graph(data)
