<img src="https://capsule-render.vercel.app/api?type=waving&color=gradient&customColorList=6,11,20&height=220&section=header&text=GraphMind&fontSize=72&fontColor=f6c90e&animation=twinkling&fontAlignY=38&desc=GraphRAG%20from%20Scratch%20%E2%80%94%20Knowledge%20Graph%20%2B%20LLM%20Q%26A&descAlignY=60&descSize=20&descColor=ffffff" width="100%"/>

<div align="center">

[![Typing SVG](https://readme-typing-svg.demolab.com?font=Fira+Code&duration=3000&pause=600&color=F6C90E&center=true&vCenter=true&width=680&lines=GraphRAG+from+Scratch;Turn+documents+into+a+knowledge+graph;Multi-hop+reasoning+over+your+own+data;Build+once+%E2%80%94+query+forever;Local+embeddings+%C2%B7+free+to+run)](https://git.io/typing-svg)

<br/>

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](#)
[![License](https://img.shields.io/badge/License-MIT-22c55e?style=for-the-badge)](#)
[![Groq](https://img.shields.io/badge/Groq-Free_Tier-f97316?style=for-the-badge)](#)
[![Mistral](https://img.shields.io/badge/Mistral-AI-0ea5e9?style=for-the-badge)](#)
[![Anthropic](https://img.shields.io/badge/Anthropic-Claude-7c3aed?style=for-the-badge)](#)
[![Streamlit](https://img.shields.io/badge/Demo-Streamlit-ff4b4b?style=for-the-badge&logo=streamlit&logoColor=white)](#)

<br/>

[🚀 Quick Start](#-quick-start) · [🖥️ Demo](#️-interactive-demo) · [📖 CLI Reference](#-cli-reference) · [🏗️ Architecture](#️-architecture) · [🗺️ Roadmap](#️-roadmap)

</div>

---

## 🆚 Why GraphRAG?

GraphMind turns raw documents into a queryable knowledge graph. Instead of treating text as flat chunks, it extracts named entities and relationships, clusters them into topic communities with the Leiden algorithm, and answers questions by traversing the graph — enabling multi-hop reasoning and corpus-wide synthesis that vector search alone cannot deliver.

<table>
<thead>
<tr><th></th><th>Standard RAG</th><th>🧠 GraphMind (GraphRAG)</th></tr>
</thead>
<tbody>
<tr><td>Data structure</td><td>Flat document chunks</td><td>Hierarchical knowledge graph</td></tr>
<tr><td>Relationship understanding</td><td>Implicit (embedding proximity)</td><td>Explicit (typed, weighted edges)</td></tr>
<tr><td>Multi-hop queries</td><td>❌ Unreliable</td><td>✅ Natural (graph traversal)</td></tr>
<tr><td>Global / thematic questions</td><td>❌ Struggles</td><td>✅ Community-level synthesis</td></tr>
<tr><td>Explainability</td><td>❌ Black box</td><td>✅ Entities + edges + communities</td></tr>
<tr><td>Embedding cost</td><td>💸 Often paid API</td><td>🆓 Local MiniLM on CPU</td></tr>
</tbody>
</table>

### Standard RAG vs GraphMind — side by side

```mermaid
graph TB
    subgraph SR ["❌  Standard RAG"]
        direction LR
        D1[📄 Docs] --> CH[Chunks] --> EM[Embeddings] --> VDB[(Vector DB)]
        Q1[🔍 Query] --> VDB --> LL1[LLM] --> A1[Answer]
    end

    subgraph GM ["✅  GraphMind — GraphRAG"]
        direction LR
        D2[📄 Docs] --> CH2[Chunks] --> EX[LLM Extract]
        EX --> KG[(Knowledge\nGraph)]
        KG --> CD[Leiden\nCommunities]
        CD --> SU[Community\nSummaries]
        SU --> EB[(Embeddings)]
        Q2[🔍 Query] --> EB
        EB -->|local| BS[BFS Subgraph]
        EB -->|global| CS[Community\nContext]
        BS --> LL2[LLM] --> A2[Grounded\nAnswer]
        CS --> LL2
    end

    style SR fill:#1a1a2e,stroke:#ef4444,color:#fff
    style GM fill:#0a1628,stroke:#22c55e,color:#fff
```

---

## 🕸️ Sample Knowledge Graph

> This is what GraphMind actually builds from your documents — typed entities and weighted relationships extracted by the LLM, clustered into communities.

```mermaid
graph LR
    OAI["🏢 OpenAI"]
    ANT["🏢 Anthropic"]
    DM["🏢 Google DeepMind"]
    GGL["🏢 Google"]
    MS["🏢 Microsoft"]

    SA["👤 Sam Altman"]
    DA["👤 Dario Amodei"]
    DH["👤 Demis Hassabis"]
    IA["👤 Ilya Sutskever"]

    GPT["🤖 GPT-4"]
    CLD["🤖 Claude"]
    GEM["🤖 Gemini"]
    AF["🔬 AlphaFold"]
    CAI["📋 Constitutional AI"]

    SA  -->|"CEO_OF"| OAI
    IA  -->|"CO_FOUNDED"| OAI
    DA  -->|"CEO_OF"| ANT
    DA  -->|"FORMERLY_AT"| OAI
    DH  -->|"CEO_OF"| DM

    OAI -->|"DEVELOPED"| GPT
    ANT -->|"DEVELOPED"| CLD
    DM  -->|"DEVELOPED"| GEM
    DM  -->|"DEVELOPED"| AF

    CLD -->|"TRAINED_WITH"| CAI

    MS  -->|"INVESTED_IN"| OAI
    GGL -->|"ACQUIRED"| DM
    GGL -->|"INVESTED_IN"| ANT

    classDef org    fill:#0f3460,stroke:#4a9eff,color:#fff,rx:6
    classDef person fill:#1a1f2e,stroke:#f6c90e,color:#fff,rx:6
    classDef model  fill:#1a1f2e,stroke:#22c55e,color:#fff,rx:6
    classDef concept fill:#1a1f2e,stroke:#a29bfe,color:#fff,rx:6

    class OAI,ANT,DM,GGL,MS org
    class SA,DA,DH,IA person
    class GPT,CLD,GEM,AF model
    class CAI concept
```

<div align="center">

🟦 Organizations &nbsp;&nbsp; 🟨 People &nbsp;&nbsp; 🟩 AI Models &nbsp;&nbsp; 🟪 Concepts

</div>

---

## 🏗️ Architecture

### Indexing Pipeline

```mermaid
flowchart TD
    IN(["📄 Input Documents\n.txt · .md · .pdf"])

    IN  --> S1["① Load\nRead files from data/input/"]
    S1  --> S2["② Chunk\n~600 tokens · overlapping windows"]
    S2  --> S3["③ Extract  🤖\nLLM tool-use → Entities + Relations"]
    S3  --> S4["④ Resolve\nCanonical form + rapidfuzz fuzzy dedup"]
    S4  --> S5["⑤ Build Graph\nNetworkX undirected weighted graph"]
    S5  --> S6["⑥ Leiden  🔬\nCommunity detection · igraph + leidenalg"]
    S6  --> S7["⑦ Summarize  🤖\nLLM narrative summary per community"]
    S7  --> S8["⑧ Embed\nall-MiniLM-L6-v2 · 384-dim · CPU · free"]
    S8  --> IDX[("💾 data/index/\nJSON + .npy artifacts")]

    style IN  fill:#1a1f2e,stroke:#f6c90e,color:#fff
    style IDX fill:#1a1f2e,stroke:#4a9eff,color:#fff
    style S3  fill:#0f3460,stroke:#4a9eff,color:#fff
    style S6  fill:#0f3460,stroke:#22c55e,color:#fff
    style S7  fill:#0f3460,stroke:#4a9eff,color:#fff
    style S8  fill:#0f3460,stroke:#a29bfe,color:#fff
```

### Query Engine

```mermaid
flowchart LR
    Q(["🔍 User Query"]) --> EMB["Embed\nMiniLM-L6-v2"]

    EMB --> LS1["Top-K seed entities\nby cosine similarity"]
    LS1 --> LS2["BFS 2-hop\nneighborhood expansion"]
    LS2 --> LS3["Subgraph context\nentities + relationships"]

    EMB --> GS1["Rank all community\nsummaries by similarity"]
    GS1 --> GS2["Top-K\ncommunity summaries"]

    LS3 --> LLM(["🤖 LLM"])
    GS2 --> LLM
    LLM --> ANS(["✅ Grounded Answer"])

    subgraph LOCAL ["🎯  Local Search — specific facts"]
        LS1
        LS2
        LS3
    end

    subgraph GLOBAL ["🌐  Global Search — themes & synthesis"]
        GS1
        GS2
    end

    style Q   fill:#1a1f2e,stroke:#f6c90e,color:#fff
    style LLM fill:#0f3460,stroke:#4a9eff,color:#fff
    style ANS fill:#1a1f2e,stroke:#22c55e,color:#fff
```

### Query Sequence — what happens under the hood

```mermaid
sequenceDiagram
    actor User
    participant CLI  as 🖥️ CLI / Demo
    participant EMB  as 🔢 Embedder
    participant IDX  as 💾 Index Store
    participant LLM  as 🤖 LLM

    User ->> CLI : python cli.py query "Who founded Anthropic?"
    CLI  ->> EMB : embed(query)
    EMB -->> CLI : query_vector  [384-dim float32]

    alt Local Search
        CLI  ->> IDX : cosine_top_k(query_vec, entity_matrix, k=10)
        IDX -->> CLI : seed_entity_ids  [Anthropic, Dario Amodei …]
        CLI  ->> IDX : bfs_expand(seeds, hops=2)
        IDX -->> CLI : subgraph  [N nodes, M edges]
        CLI  ->> LLM : complete(system, entities+rels context, query)
    else Global Search
        CLI  ->> IDX : cosine_top_k(query_vec, community_matrix, k=20)
        IDX -->> CLI : ranked_community_summaries
        CLI  ->> LLM : complete(system, community summaries, query)
    end

    LLM -->> CLI : grounded answer text
    CLI -->> User : answer  +  context stats
```

---

## ✨ Features

<table>
<tr>
<td width="50%">

🔧 **Zero RAG Frameworks**  
Pure Python from first principles — no LangChain, no LlamaIndex. Every stage is readable and hackable.

🔌 **Three LLM Providers**  
Groq (free) · Mistral (free tier) · Anthropic Claude. Switch with a single env var.

🛠️ **Structured Extraction**  
LLM forced via tool-use / function-calling to emit typed JSON — no brittle regex parsing.

🔬 **Leiden Community Detection**  
`leidenalg` + `python-igraph` with automatic NetworkX Louvain fallback.

🔗 **Three-Pass Entity Resolution**  
Canonical normalisation → `rapidfuzz` fuzzy matching → deduplication across chunks.

</td>
<td width="50%">

🗺️ **Two Query Modes**  
Local (entity BFS neighbourhood) and Global (community map-reduce synthesis).

🆓 **Free Local Embeddings**  
`all-MiniLM-L6-v2` runs on CPU — zero embedding API cost ever.

💾 **Persistent Index**  
Plain JSON + `.npy` artifacts. Index once, query unlimited times.

🖥️ **Interactive Web UI**  
Streamlit demo with live `pyvis` knowledge graph, highlighted subgraphs, and sample queries.

📄 **Multi-format Ingestion**  
`.txt`, `.md`, and `.pdf` (via `pypdf`) out of the box.

</td>
</tr>
</table>

---

## 🧩 Data Model

```mermaid
erDiagram
    DOCUMENT {
        string doc_id
        string source
        string text
    }
    CHUNK {
        string chunk_id
        string doc_id
        string text
        int    start_char
        int    end_char
    }
    ENTITY {
        string entity_id
        string name
        string entity_type
        string description
    }
    RELATIONSHIP {
        string rel_id
        string source_entity_id
        string target_entity_id
        string relation_type
        float  weight
    }
    COMMUNITY {
        string community_id
        int    level
        list   entity_ids
    }
    COMMUNITY_SUMMARY {
        string community_id
        string summary
        float  importance_score
    }
    EMBEDDING_RECORD {
        string record_id
        string record_type
        string text
    }

    DOCUMENT      ||--o{ CHUNK              : "split into"
    CHUNK         ||--o{ ENTITY             : "yields"
    CHUNK         ||--o{ RELATIONSHIP       : "yields"
    ENTITY        ||--o{ RELATIONSHIP       : "participates in"
    ENTITY        }o--|{ COMMUNITY          : "member of"
    COMMUNITY     ||--|| COMMUNITY_SUMMARY  : "summarised as"
    ENTITY        ||--|| EMBEDDING_RECORD   : "embedded as"
    COMMUNITY_SUMMARY ||--|| EMBEDDING_RECORD : "embedded as"
```

---

## 📦 Tech Stack

| Layer | Library | Role |
|---|---|---|
| LLM · Groq | `openai` SDK | `llama-3.3-70b-versatile` via OpenAI-compat endpoint |
| LLM · Mistral | `openai` SDK | `mistral-small-latest` via OpenAI-compat endpoint |
| LLM · Anthropic | `anthropic` SDK | Haiku for extraction · Sonnet for answers |
| Knowledge graph | `networkx` | Undirected weighted graph · node-link JSON |
| Community detection | `leidenalg` + `python-igraph` | Leiden algorithm · Louvain fallback |
| Entity resolution | `rapidfuzz` | `token_sort_ratio` within entity-type groups |
| Embeddings | `sentence-transformers` | `all-MiniLM-L6-v2` · 384-dim · CPU · free |
| Vector search | `numpy` | Pre-normalised cosine via matrix multiply — no FAISS needed |
| PDF ingestion | `pypdf` | Text-layer PDF extraction |
| Web demo | `streamlit` + `pyvis` | Interactive graph explorer |
| Config | `python-dotenv` | `.env` key management |

---

## 📋 Requirements

- Python **3.10 – 3.13**
- At least one API key:

| Provider | Cost | Link |
|---|---|---|
| ⭐ **Groq** (recommended) | Free, no credit card | [console.groq.com/keys](https://console.groq.com/keys) |
| Mistral | Free tier | [console.mistral.ai/api-keys](https://console.mistral.ai/api-keys) |
| Anthropic | Paid | [console.anthropic.com](https://console.anthropic.com/) |

---

## 🛠️ Installation

```bash
# 1. Clone
git clone https://github.com/your-username/graphmind.git
cd graphmind

# 2. Virtual environment
python -m venv venv
venv\Scripts\activate        # Windows
source venv/bin/activate     # macOS / Linux

# 3. Install
pip install -r requirements.txt
```

---

## ⚙️ Configuration

```bash
cp .env.example .env
```

```env
# Choose backend: groq | mistral | anthropic
LLM_PROVIDER=groq

GROQ_API_KEY=gsk_...
MISTRAL_API_KEY=...
ANTHROPIC_API_KEY=sk-ant-...
```

### Provider model defaults

| `LLM_PROVIDER` | Extraction | Summarization · Answer |
|---|---|---|
| `groq` | `llama-3.3-70b-versatile` | `llama-3.3-70b-versatile` |
| `mistral` | `mistral-small-latest` | `mistral-small-latest` |
| `anthropic` | `claude-haiku-4-5-20251001` | `claude-sonnet-4-6` |

> [!TIP]
> **Groq is the recommended default** — it's free, fast, and Llama 3.3 70B handles function calling reliably.

---

## 🚀 Quick Start

### 1 · Add documents

Drop `.txt`, `.md`, or `.pdf` files into `data/input/`.  
Three sample AI-company documents are included — ready to query immediately.

### 2 · Build the index

```bash
python cli.py index
```

```
[INFO] Stage 1/8: Loading documents ...       3 documents loaded.
[INFO] Stage 2/8: Chunking documents ...      12 chunks created.
[INFO] Stage 3/8: Extracting entities ...
[INFO]   chunk 1/12  chunk 2/12  ...  chunk 12/12
[INFO] Stage 4/8: Resolving entities ...      87 → 61 entities
[INFO] Stage 5/8: Building knowledge graph... 61 nodes, 94 edges
[INFO] Stage 6/8: Detecting communities ...   8 communities detected.
[INFO] Stage 7/8: Summarizing communities ... 8/8 done.
[INFO] Stage 8/8: Embedding ...               69 records, dim=384
[INFO] Index complete → data\index
```

### 3 · Query

```bash
# Specific facts — local graph traversal
python cli.py query "Who are the key researchers at Anthropic?"

# Corpus-wide synthesis — global community search
python cli.py query "What are the main AI safety approaches?" --mode global
```

---

## 🖥️ Interactive Demo

GraphMind ships with a Streamlit web app — explore the live knowledge graph visually and run queries without touching the terminal.

```bash
Demo\run.bat                  # Windows one-click launcher

streamlit run Demo/app.py     # Or manually (venv active)
# → http://localhost:8501
```

```mermaid
flowchart LR
    LAND["🏠 Landing\n━━━━━━━━━━\nFull knowledge graph\ncolored by community\n\nStat cards:\nEntities · Edges\nCommunities"]
    QUERY["🔍 Query\n━━━━━━━━━━\nFree-text input\n\nSample question\ndropdown\n\nMode: local / global"]
    ANS["💬 Answer\n━━━━━━━━━━\nLLM response\n\nMetric cards:\nsubgraph size\nseed entities"]
    GRAPH["🕸️ Knowledge Graph\n━━━━━━━━━━\nHighlighted subgraph\nor community nodes\n\nDimmed: rest of graph"]
    CTX["📋 Context\n━━━━━━━━━━\nEntity tags\nRelationships\n\nor community\nsummaries"]

    LAND --> QUERY
    QUERY --> ANS
    QUERY --> GRAPH
    QUERY --> CTX

    style LAND  fill:#1a1f2e,stroke:#f6c90e,color:#fff
    style QUERY fill:#0f3460,stroke:#4a9eff,color:#fff
    style ANS   fill:#1a1f2e,stroke:#22c55e,color:#fff
    style GRAPH fill:#1a1f2e,stroke:#4a9eff,color:#fff
    style CTX   fill:#1a1f2e,stroke:#a29bfe,color:#fff
```

> [!NOTE]
> The demo reads the same `data/index/` artifacts as the CLI — index once, use both interfaces freely.

---

## 📖 CLI Reference

<details>
<summary><strong>⬛ index</strong> — Build the knowledge graph index</summary>

<br/>

```
python cli.py index [OPTIONS]
```

| Option | Description |
|---|---|
| `--force` | Force full rebuild even if index exists |
| `--input PATH` | Override input directory (default: `data/input`) |
| `--provider groq\|mistral\|anthropic` | Override `LLM_PROVIDER` for this run |

```bash
python cli.py index                                      # standard build
python cli.py index --force --provider mistral           # rebuild with Mistral
python cli.py index --input /path/to/docs --force        # custom directory
```

</details>

<details>
<summary><strong>🔍 query</strong> — Ask questions against the index</summary>

<br/>

```
python cli.py query QUESTION [OPTIONS]
```

| Option | Default | Description |
|---|---|---|
| `--mode` | `local` | `local` = entity graph traversal · `global` = community synthesis |
| `--provider` | from `.env` | Override LLM provider for this query |

```bash
# Local — entity-focused
python cli.py query "Who founded OpenAI?"
python cli.py query "What did DeepMind achieve with AlphaFold?" --mode local

# Global — corpus-wide synthesis
python cli.py query "What are the main themes?" --mode global
python cli.py query "Compare AI safety approaches" --mode global --provider mistral
```

</details>

---

## 🔍 Query Modes

```mermaid
flowchart TD
    USE{"What kind\nof question?"}

    USE -->|"Who · What · When\nSpecific entity or fact"| LOC["🎯 Local Search\n--mode local  (default)"]
    USE -->|"Themes · Patterns\nComparisons · Synthesis"| GLO["🌐 Global Search\n--mode global"]

    LOC --> L1["Embed query\nMiniLM-L6-v2"]
    L1  --> L2["Cosine top-K\nseed entities"]
    L2  --> L3["BFS 2-hop\nneighborhood expansion"]
    L3  --> L4["Build context\nentities + relationships"]
    L4  --> L5(["🤖 LLM → Answer"])

    GLO --> G1["Embed query\nMiniLM-L6-v2"]
    G1  --> G2["Rank all community\nsummaries by similarity"]
    G2  --> G3["Assemble top-K\nsummary context"]
    G3  --> G4(["🤖 LLM → Answer"])

    style LOC fill:#0f3460,stroke:#4a9eff,color:#fff
    style GLO fill:#0f3460,stroke:#f6c90e,color:#fff
    style L5  fill:#1a1f2e,stroke:#22c55e,color:#fff
    style G4  fill:#1a1f2e,stroke:#22c55e,color:#fff
```

> [!TIP]
> Use **local** for *"who/what/when"* questions about specific people, companies, or events.  
> Use **global** for *"what are the themes / how do things compare"* across the whole corpus.

---

## 📁 Project Structure

```
graphmind/
├── graphmind/
│   ├── ingestion/
│   │   ├── loader.py          # .txt / .md / .pdf → Document objects
│   │   └── chunker.py         # Sliding-window chunking with sentence-boundary snapping
│   ├── extraction/
│   │   ├── prompts.py         # All LLM prompt templates + tool schemas
│   │   ├── extractor.py       # EntityExtractor — LLM function calling per chunk
│   │   └── resolver.py        # Canonical + rapidfuzz fuzzy entity deduplication
│   ├── graph/
│   │   └── builder.py         # NetworkX graph construction + serialization
│   ├── community/
│   │   ├── detector.py        # Leiden detection (igraph) with Louvain fallback
│   │   └── summarizer.py      # LLM narrative summaries per community
│   ├── embedding/
│   │   └── embedder.py        # sentence-transformers embeddings (entities + communities)
│   ├── storage/
│   │   └── store.py           # IndexStore — JSON + .npy read/write
│   ├── query/
│   │   ├── local_search.py    # Cosine seeds → BFS → subgraph → LLM answer
│   │   └── global_search.py   # Community rank → top-K summaries → LLM synthesis
│   ├── llm.py                 # Unified Groq / Mistral / Anthropic adapter
│   ├── pipeline.py            # IndexingPipeline — orchestrates all 8 stages
│   └── utils.py               # Logging · RateLimiter · retry_with_backoff
├── Demo/
│   ├── app.py                 # Streamlit web UI — pyvis graph + query interface
│   ├── requirements.txt       # streamlit · pyvis
│   └── run.bat                # Windows one-click launcher
├── data/
│   ├── input/                 # ← put your documents here
│   └── index/                 # auto-generated artifacts (git-ignored)
│       ├── chunks.json
│       ├── entities.json
│       ├── relationships.json
│       ├── graph.json
│       ├── communities.json
│       ├── community_summaries.json
│       ├── embeddings.npy
│       └── embedding_meta.json
├── config.py                  # All tuneable parameters
├── cli.py                     # Entry point
├── requirements.txt
├── .env.example
└── .env                       # API keys — never commit
```

---

## 🎛️ Advanced Configuration

<details>
<summary>All tuneable parameters in <code>config.py</code></summary>

<br/>

| Parameter | Default | Description |
|---|---|---|
| `chunk_size` | `600` | Approximate tokens per chunk (×4 = chars) |
| `chunk_overlap` | `100` | Overlap tokens between adjacent chunks |
| `leiden_resolution` | `1.0` | Community granularity — higher = more, smaller communities |
| `local_search_max_hops` | `2` | BFS depth from seed entities |
| `local_search_top_k_entities` | `10` | Seed entities by cosine similarity |
| `global_search_top_k_communities` | `20` | Communities in global context |
| `max_context_tokens` | `8000` | Hard cap on LLM context (×4 chars) |
| `requests_per_minute` | `30` | API rate limiter |
| `embedding_model` | `all-MiniLM-L6-v2` | Any `sentence-transformers` model |
| `entity_types` | 6 types | `PERSON · ORGANIZATION · LOCATION · CONCEPT · EVENT · PRODUCT` |

</details>

---

## 💾 Index Artifacts

<details>
<summary>Files written to <code>data/index/</code> after <code>python cli.py index</code></summary>

<br/>

| File | Contents |
|---|---|
| `chunks.json` | Text chunks with source metadata |
| `entities.json` | Deduplicated named entities + descriptions |
| `relationships.json` | Typed, weighted entity-pair relationships |
| `graph.json` | Full NetworkX graph in node-link JSON |
| `communities.json` | Leiden community membership |
| `community_summaries.json` | LLM narrative summaries per community |
| `embeddings.npy` | Float32 matrix `(N, 384)` — entities + communities |
| `embedding_meta.json` | Row index mapping into `embeddings.npy` |

All artifacts are plain JSON / NumPy — fully inspectable without any tooling.  
Rebuild anytime with `python cli.py index --force`.

</details>

---

## 💰 Cost Estimate

> [!IMPORTANT]
> Embeddings are **always free** — `all-MiniLM-L6-v2` runs locally on CPU. Only LLM API calls cost money.

For ~10 documents (~50,000 words, ~47 chunks):

| Stage | Groq | Mistral | Anthropic |
|---|:---:|:---:|:---:|
| Extraction (47 chunks) | 🆓 $0.00 | 🆓 $0.00 | ~$0.45 (Haiku) |
| Summarization (10 communities) | 🆓 $0.00 | 🆓 $0.00 | ~$0.24 (Sonnet) |
| Each query | 🆓 $0.00 | 🆓 $0.00 | ~$0.01 (Sonnet) |

Index once → query for free forever (with Groq or Mistral).

---

## 📄 Supported Formats

| Format | Support | Notes |
|---|:---:|---|
| `.txt` | ✅ Native | |
| `.md` | ✅ Native | |
| `.pdf` | ✅ Via `pypdf` | Text-layer only; scanned PDFs not supported |
| `.docx` / `.html` | 🔲 Planned | Extend `graphmind/ingestion/loader.py` |

---

## 🐛 Troubleshooting

<details>
<summary><strong>No documents found in data/input</strong></summary>

Place at least one `.txt`, `.md`, or `.pdf` file in `data/input/` before running `index`.

</details>

<details>
<summary><strong>API key not set in .env</strong></summary>

Copy `.env.example` to `.env` and add your key. Confirm `.env` is in the project root (same level as `cli.py`).

</details>

<details>
<summary><strong>Leiden falls back to Louvain</strong></summary>

This is a warning, not an error — communities are still valid. For Leiden specifically:

```bash
pip install python-igraph leidenalg
```

</details>

<details>
<summary><strong>LLM returned empty extraction for a chunk</strong></summary>

The chunk may be too short or contain no entity-bearing content (e.g. a cover page). It is skipped at INFO level — the pipeline continues normally.

</details>

<details>
<summary><strong>Rate limit errors during indexing</strong></summary>

Lower `requests_per_minute` in `config.py` (default: 30). Groq free tier supports ~30 req/min for Llama 3.3 70B.

</details>

---

## 🗺️ Roadmap

```mermaid
gantt
    title GraphMind Roadmap
    dateFormat YYYY-MM
    axisFormat %b %Y

    section Completed
    Core indexing pipeline         :done, 2025-01, 2025-03
    Three LLM providers            :done, 2025-02, 2025-04
    Local + Global search          :done, 2025-03, 2025-05
    Streamlit web UI               :done, 2025-05, 2026-06

    section Planned
    Incremental indexing           :2026-07, 2026-09
    Multi-level Leiden hierarchy   :2026-08, 2026-10
    FastAPI REST server            :2026-09, 2026-11
    DOCX and HTML ingestion        :2026-09, 2026-10
    Async batch extraction         :2026-10, 2026-12
```

- [x] Core 8-stage indexing pipeline
- [x] Three LLM providers — Groq · Mistral · Anthropic
- [x] Local + Global search modes
- [x] Interactive web UI — Streamlit + pyvis (`Demo/`)
- [ ] Incremental indexing — add docs without full rebuild
- [ ] Multi-level Leiden hierarchy — levels 1 · 2 · 3
- [ ] REST API server — `FastAPI`
- [ ] DOCX and HTML ingestion
- [ ] Async batch extraction for large corpora

---

## 🤝 Contributing

Pull requests are welcome. For major changes please open an issue first.

```bash
git checkout -b feature/my-feature
# make changes
git commit -m "add: my feature"
git push origin feature/my-feature
# open a pull request
```

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.

---

## 📚 References

- [From Local to Global: A Graph RAG Approach to Query-Focused Summarization](https://arxiv.org/abs/2404.16130) — Edge et al., Microsoft Research, 2024
- [microsoft/graphrag](https://github.com/microsoft/graphrag) — official Microsoft implementation
- [Leiden algorithm](https://www.nature.com/articles/s41598-019-41695-z) — Traag et al., 2019
- [Sentence-BERT](https://arxiv.org/abs/1908.10084) — Reimers & Gurevych, 2019

---

<div align="center">

*Built with Python 3.13 · NetworkX · Leiden · sentence-transformers · Streamlit*

</div>

<img src="https://capsule-render.vercel.app/api?type=waving&color=gradient&customColorList=6,11,20&height=120&section=footer" width="100%"/>
