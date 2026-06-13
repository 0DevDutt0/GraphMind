import argparse
import sys

from config import Config
from graphmind.llm import LLMAdapter
from graphmind.pipeline import IndexingPipeline
from graphmind.storage.store import IndexStore
from graphmind.embedding.embedder import Embedder
from graphmind.query.local_search import LocalSearcher
from graphmind.query.global_search import GlobalSearcher
from graphmind.utils import get_logger

logger = get_logger("graphmind")


def cmd_index(args, config: Config):
    pipeline = IndexingPipeline(config)
    pipeline.run(force_rebuild=args.force)


def cmd_query(args, config: Config):
    store = IndexStore(config.index_dir)
    if not store.index_exists():
        print("No index found. Run `python cli.py index` first.")
        sys.exit(1)

    query_text = " ".join(args.query_text)
    mode = args.mode

    llm = LLMAdapter(config)
    embedder = Embedder(config.embedding_model)

    entities = store.load_entities()
    relationships = store.load_relationships()
    graph = store.load_graph()
    community_summaries = store.load_community_summaries()
    embedding_records, embedding_matrix = store.load_embeddings()

    print(f"\nProvider: {config.llm_provider} | Mode: {mode}")
    print(f"Query: {query_text}\n")
    print("-" * 60)

    if mode == "local":
        searcher = LocalSearcher(
            graph=graph,
            entities=entities,
            relationships=relationships,
            embedding_records=embedding_records,
            embedding_matrix=embedding_matrix,
            embedder=embedder,
            llm=llm,
            config=config,
        )
        result = searcher.search(query_text)
        print(result.answer)
        print("\n--- Context used ---")
        print(f"Subgraph nodes: {result.subgraph_size}")
        print(f"Entities: {', '.join(result.entities_used[:8])}")

    elif mode == "global":
        searcher = GlobalSearcher(
            community_summaries=community_summaries,
            embedding_records=embedding_records,
            embedding_matrix=embedding_matrix,
            embedder=embedder,
            llm=llm,
            config=config,
        )
        result = searcher.search(query_text)
        print(result.answer)
        print("\n--- Context used ---")
        print(f"Communities ranked: {result.num_communities_ranked}")
        print(f"Community IDs: {', '.join(result.communities_used)}")


def main():
    parser = argparse.ArgumentParser(
        description="GraphMind — GraphRAG from Scratch",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python cli.py index\n"
            "  python cli.py index --force\n"
            "  python cli.py query 'Who founded Acme Corp?' --mode local\n"
            "  python cli.py query 'What are the main themes?' --mode global\n"
        ),
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    index_p = subparsers.add_parser("index", help="Build the graph index from documents")
    index_p.add_argument("--input", default=None, help="Override input directory")
    index_p.add_argument("--force", action="store_true", help="Force full rebuild")
    index_p.add_argument("--provider", default=None, choices=["groq", "mistral", "anthropic"],
                         help="Override LLM_PROVIDER from .env")

    query_p = subparsers.add_parser("query", help="Query the graph index")
    query_p.add_argument("query_text", nargs="+", help="The question to ask")
    query_p.add_argument("--mode", choices=["local", "global"], default="local")
    query_p.add_argument("--provider", default=None, choices=["groq", "mistral", "anthropic"],
                         help="Override LLM_PROVIDER from .env")

    args = parser.parse_args()
    config = Config()

    # Allow CLI override of provider
    if hasattr(args, "provider") and args.provider:
        config.llm_provider = args.provider
        config.__post_init__()  # re-compute model defaults for new provider

    if args.command == "index":
        if args.input:
            from pathlib import Path
            config.input_dir = Path(args.input)
        cmd_index(args, config)
    elif args.command == "query":
        cmd_query(args, config)


if __name__ == "__main__":
    main()
