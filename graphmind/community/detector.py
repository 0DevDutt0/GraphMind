from dataclasses import dataclass, field

import networkx as nx

from ..utils import get_logger

logger = get_logger(__name__)


@dataclass
class Community:
    community_id: str
    level: int
    entity_ids: list[str]
    entity_names: list[str]


def _leiden_igraph(graph: nx.Graph, resolution: float) -> dict[str, int]:
    """Run Leiden via python-igraph + leidenalg. Returns {node_id: community_label}."""
    import igraph as ig
    import leidenalg

    node_list = list(graph.nodes())
    node_index = {n: i for i, n in enumerate(node_list)}

    edges = [(node_index[u], node_index[v]) for u, v in graph.edges()]
    weights = [graph[u][v].get("weight", 1.0) for u, v in graph.edges()]

    ig_graph = ig.Graph(n=len(node_list), edges=edges, directed=False)
    ig_graph.es["weight"] = weights

    partition = leidenalg.find_partition(
        ig_graph,
        leidenalg.RBConfigurationVertexPartition,
        weights="weight",
        resolution_parameter=resolution,
        seed=42,
    )

    return {node_list[i]: partition.membership[i] for i in range(len(node_list))}


def _louvain_fallback(graph: nx.Graph) -> dict[str, int]:
    """NetworkX Louvain as fallback when igraph/leidenalg unavailable."""
    from networkx.algorithms.community import greedy_modularity_communities

    communities = list(greedy_modularity_communities(graph, weight="weight"))
    node_to_label: dict[str, int] = {}
    for label, community in enumerate(communities):
        for node in community:
            node_to_label[node] = label
    return node_to_label


def _assign_labels(graph: nx.Graph, resolution: float) -> dict[str, int]:
    try:
        return _leiden_igraph(graph, resolution)
    except Exception as e:
        logger.warning(f"Leiden (igraph) failed ({e}), falling back to NetworkX Louvain")
        return _louvain_fallback(graph)


def detect_communities(
    graph: nx.Graph,
    resolution: float = 1.0,
) -> list[Community]:
    if graph.number_of_nodes() == 0:
        logger.warning("Empty graph — no communities to detect.")
        return []

    components = list(nx.connected_components(graph))
    if len(components) > 1:
        logger.info(
            f"Graph has {len(components)} connected components; "
            "running detection on each separately."
        )

    # Run community detection per connected component, then merge results
    global_label_offset = 0
    node_to_global_label: dict[str, int] = {}

    for component in components:
        subgraph = graph.subgraph(component)
        sub_nodes = list(subgraph.nodes())

        if subgraph.number_of_nodes() < 2:
            # Singleton gets its own community
            node_to_global_label[sub_nodes[0]] = global_label_offset
            global_label_offset += 1
            continue

        local_labels = _assign_labels(subgraph, resolution)
        local_max = max(local_labels.values(), default=-1)
        for node, label in local_labels.items():
            node_to_global_label[node] = label + global_label_offset
        global_label_offset += local_max + 1

    # Group nodes by global community label
    label_to_nodes: dict[int, list[str]] = {}
    for node, label in node_to_global_label.items():
        label_to_nodes.setdefault(label, []).append(node)

    communities: list[Community] = []
    for i, (label, node_ids) in enumerate(sorted(label_to_nodes.items())):
        entity_names = [graph.nodes[nid].get("name", nid) for nid in node_ids]
        communities.append(Community(
            community_id=f"comm-{i + 1:04d}",
            level=0,
            entity_ids=node_ids,
            entity_names=entity_names,
        ))

    logger.info(f"Detected {len(communities)} communities")
    return communities
