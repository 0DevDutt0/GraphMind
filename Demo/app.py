"""
GraphMind — Interactive Streamlit Demo

Run from the project root:
    streamlit run Demo/app.py
"""
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import networkx as nx
import streamlit as st
import streamlit.components.v1 as components

from config import Config
from graphmind.embedding.embedder import Embedder
from graphmind.llm import LLMAdapter
from graphmind.query.global_search import GlobalSearcher
from graphmind.query.local_search import LocalSearcher
from graphmind.storage.store import IndexStore

# ── Page config ───────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="GraphMind Demo",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
.answer-box {
    background: #111827;
    border-left: 4px solid #f6c90e;
    padding: 1rem 1.4rem;
    border-radius: 0 8px 8px 0;
    line-height: 1.75;
    font-size: 0.95rem;
    white-space: pre-wrap;
}
.tag {
    display: inline-block;
    background: #1e3a5f;
    color: #90caf9;
    padding: 2px 10px;
    border-radius: 12px;
    font-size: 0.80rem;
    margin: 2px 3px;
}
.pipeline-step {
    background: #1a1f2e;
    border-radius: 6px;
    padding: 4px 10px;
    margin: 2px 0;
    font-size: 0.82rem;
}
</style>
""", unsafe_allow_html=True)

# ── Constants ─────────────────────────────────────────────────────────────────

SAMPLES = [
    "Who are the key researchers at Anthropic?",
    "What did DeepMind achieve with AlphaFold?",
    "How is OpenAI connected to Microsoft?",
    "What is Constitutional AI?",
    "Who founded DeepMind and where are they now?",
    "What AI models has Google DeepMind released?",
]

_PALETTE = [
    "#4a9eff", "#f6c90e", "#ff6b6b", "#4ecdc4", "#96ceb4",
    "#a29bfe", "#fd79a8", "#45b7d1", "#6c5ce7", "#00b894",
    "#e17055", "#ffeaa7", "#74b9ff", "#55efc4", "#fdcb6e",
]

# ── Sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.title("🧠 GraphMind")
    st.caption("GraphRAG · Knowledge Graph Q&A")
    st.divider()

    provider = st.selectbox("LLM Provider", ["groq", "mistral", "anthropic"])
    mode = st.radio(
        "Search Mode",
        ["local", "global"],
        captions=["Entity subgraph BFS", "Community summary synthesis"],
    )
    st.divider()

    with st.expander("⚙️ How it works", expanded=False):
        st.markdown("""
**Offline indexing pipeline**

1. Ingest `.txt` / `.md` / `.pdf` docs
2. Chunk with overlap (~600 tokens)
3. LLM tool-use → entities + relationships
4. Fuzzy entity deduplication (rapidfuzz)
5. Build NetworkX knowledge graph
6. Leiden community detection
7. LLM summarises each community
8. `all-MiniLM-L6-v2` embeds everything

---

**Local search**
Query → embed → top-k entity seeds
→ 2-hop BFS expansion → subgraph → LLM

**Global search**
Query → embed → rank community summaries
→ top-k summaries → LLM synthesis
        """)

# ── Index loading ─────────────────────────────────────────────────────────────

@st.cache_resource(show_spinner="Loading index…")
def load_index(prov: str):
    cfg = Config()
    cfg.llm_provider = prov
    cfg.__post_init__()
    store = IndexStore(cfg.index_dir)
    if not store.index_exists():
        return None
    emb_records, emb_matrix = store.load_embeddings()
    return {
        "config": cfg,
        "entities": store.load_entities(),
        "relationships": store.load_relationships(),
        "graph": store.load_graph(),
        "communities": store.load_communities(),
        "community_summaries": store.load_community_summaries(),
        "emb_records": emb_records,
        "emb_matrix": emb_matrix,
        "embedder": Embedder(cfg.embedding_model),
        "llm": LLMAdapter(cfg),
    }


idx = load_index(provider)
if idx is None:
    st.error("No index found. Run `python cli.py index` from the project root first.")
    st.stop()

graph: nx.Graph = idx["graph"]
communities: list[dict] = idx["communities"]

# ── Graph visualisation helpers ───────────────────────────────────────────────

def _build_graph_html(highlight_nodes: set[str] | None = None) -> str:
    from pyvis.network import Network

    comm_id_to_idx = {c["community_id"]: i for i, c in enumerate(communities)}
    node_to_comm: dict[str, str] = {}
    for comm in communities:
        for eid in comm.get("entity_ids", []):
            node_to_comm[eid] = comm["community_id"]

    active = highlight_nodes is not None

    net = Network(height="520px", width="100%", bgcolor="#0e1117", font_color="#d0d0d0")
    net.set_options("""{
      "nodes": {"shape": "dot", "font": {"size": 11, "color": "#d0d0d0"}},
      "edges": {"smooth": false},
      "physics": {
        "forceAtlas2Based": {
          "gravitationalConstant": -50,
          "centralGravity": 0.01,
          "springLength": 100,
          "springConstant": 0.05
        },
        "solver": "forceAtlas2Based",
        "stabilization": {"iterations": 200, "fit": true}
      },
      "interaction": {"hover": true, "tooltipDelay": 80, "navigationButtons": true}
    }""")

    for nid in graph.nodes():
        attrs = graph.nodes[nid]
        name = attrs.get("name", nid)
        etype = attrs.get("entity_type", "")
        desc = attrs.get("description", "")
        comm_id = node_to_comm.get(nid)
        cidx = comm_id_to_idx.get(comm_id, -1) if comm_id else -1
        base = _PALETTE[cidx % len(_PALETTE)] if cidx >= 0 else "#555555"

        if active:
            if nid in highlight_nodes:
                bg, border, size, bw = base, "#ffffff", 22, 3
            else:
                bg, border, size, bw = "#1e1e2e", "#333333", 7, 1
        else:
            bg, border, size, bw = base, base, 14, 1

        net.add_node(
            nid,
            label=name,
            color={"background": bg, "border": border},
            size=size,
            borderWidth=bw,
            title=f"<b>{name}</b><br>[{etype}]<br><small>{desc}</small>",
        )

    for u, v, edata in graph.edges(data=True):
        if active:
            both = u in highlight_nodes and v in highlight_nodes
            color = "rgba(200,200,200,0.75)" if both else "rgba(55,55,65,0.3)"
            width = 1.8 if both else 0.4
        else:
            color = "rgba(120,120,135,0.4)"
            width = 0.8
        net.add_edge(u, v, color=color, width=width, title=edata.get("description", ""))

    tmp = tempfile.NamedTemporaryFile(
        suffix=".html", delete=False, mode="w", encoding="utf-8"
    )
    net.save_graph(tmp.name)
    tmp.close()
    html = Path(tmp.name).read_text(encoding="utf-8")
    os.unlink(tmp.name)
    return html


def _nodes_for_comms(comm_ids: list[str]) -> set[str]:
    wanted = set(comm_ids)
    result: set[str] = set()
    for comm in communities:
        if comm["community_id"] in wanted:
            result.update(comm.get("entity_ids", []))
    return result

# ── Query input ───────────────────────────────────────────────────────────────

st.markdown("## 🔍 Query the Knowledge Graph")

def _fill_from_sample():
    sel = st.session_state.get("sample_sel", "")
    if sel:
        st.session_state["query_key"] = sel


st.selectbox(
    "Sample questions:",
    ["— choose a sample to fill the box below —"] + SAMPLES,
    key="sample_sel",
    on_change=_fill_from_sample,
    label_visibility="visible",
)

col_input, col_btn = st.columns([5, 1])
with col_input:
    query = st.text_input(
        "Your question",
        key="query_key",
        placeholder="e.g. Who founded Anthropic?",
        label_visibility="collapsed",
    )
with col_btn:
    run = st.button("Search →", type="primary", use_container_width=True)

# ── Execute query ─────────────────────────────────────────────────────────────

if run and query.strip():
    name_to_id = {e["name"].lower(): e["entity_id"] for e in idx["entities"]}

    with st.spinner("Querying knowledge graph…"):
        if mode == "local":
            searcher = LocalSearcher(
                graph=graph,
                entities=idx["entities"],
                relationships=idx["relationships"],
                embedding_records=idx["emb_records"],
                embedding_matrix=idx["emb_matrix"],
                embedder=idx["embedder"],
                llm=idx["llm"],
                config=idx["config"],
            )
            result = searcher.search(query)

            seed_ids = {
                name_to_id[n.lower()]
                for n in result.entities_used
                if n.lower() in name_to_id
            }
            viz_nodes: set[str] = set(seed_ids)
            for nid in seed_ids:
                if nid in graph:
                    viz_nodes.update(graph.neighbors(nid))

            answer = result.answer
            stats = {
                "Subgraph nodes": result.subgraph_size,
                "Seed entities": len(seed_ids),
                "Viz nodes": len(viz_nodes),
            }
            graph_html = _build_graph_html(highlight_nodes=viz_nodes)
            graph_caption = (
                f"**{len(viz_nodes)} nodes highlighted** — seed entities (top-k by cosine similarity) "
                f"plus their 1-hop neighbors. Rest of the graph is dimmed."
            )
            ctx_entities = result.entities_used
            ctx_rels = result.relationships_used

        else:
            searcher = GlobalSearcher(
                community_summaries=idx["community_summaries"],
                embedding_records=idx["emb_records"],
                embedding_matrix=idx["emb_matrix"],
                embedder=idx["embedder"],
                llm=idx["llm"],
                config=idx["config"],
            )
            result = searcher.search(query)

            viz_nodes = _nodes_for_comms(result.communities_used)
            answer = result.answer
            stats = {
                "Communities ranked": result.num_communities_ranked,
                "Communities used": len(result.communities_used),
                "Entities covered": len(viz_nodes),
            }
            graph_html = _build_graph_html(highlight_nodes=viz_nodes)
            graph_caption = (
                f"**{len(result.communities_used)} communities highlighted** "
                f"({len(viz_nodes)} member entities). Rest dimmed."
            )
            ctx_entities = result.communities_used
            ctx_rels = []

    # ── Display results ───────────────────────────────────────────────────────

    tab_ans, tab_graph, tab_ctx = st.tabs(["💬 Answer", "🕸️ Knowledge Graph", "📋 Context"])

    with tab_ans:
        st.markdown(f'<div class="answer-box">{answer}</div>', unsafe_allow_html=True)
        st.divider()
        cols = st.columns(len(stats))
        for col, (label, val) in zip(cols, stats.items()):
            col.metric(label, val)

    with tab_graph:
        st.caption(graph_caption)
        components.html(graph_html, height=540, scrolling=False)

    with tab_ctx:
        if mode == "local":
            st.markdown("**Entities in context**")
            tags_html = " ".join(
                f'<span class="tag">{e}</span>' for e in ctx_entities
            )
            st.markdown(tags_html, unsafe_allow_html=True)
            if ctx_rels:
                st.divider()
                st.markdown("**Relationships used**")
                for r in ctx_rels[:20]:
                    st.caption(f"• {r}")
        else:
            st.markdown("**Retrieved community summaries**")
            for cid in ctx_entities:
                summary = next(
                    (s for s in idx["community_summaries"] if s["community_id"] == cid),
                    None,
                )
                if summary:
                    key_ents = ", ".join(summary.get("key_entities", [])[:5])
                    with st.expander(f"`{cid}` — {key_ents}"):
                        st.write(summary["summary"])

# ── Landing: full graph overview ──────────────────────────────────────────────

else:
    st.divider()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Documents", len(list(Path(ROOT / "data" / "input").glob("*"))))
    c2.metric("Entities", graph.number_of_nodes())
    c3.metric("Relationships", graph.number_of_edges())
    c4.metric("Communities", len(communities))

    st.markdown("### Knowledge Graph — Full View")
    st.caption(
        "Each color = a Leiden community cluster. "
        "Hover nodes for entity details. Pan and zoom freely."
    )
    with st.spinner("Rendering graph…"):
        components.html(_build_graph_html(), height=540, scrolling=False)
