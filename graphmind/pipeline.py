from .utils import get_logger
from .llm import LLMAdapter
from .storage.store import IndexStore
from .ingestion.loader import load_documents
from .ingestion.chunker import chunk_documents
from .extraction.extractor import EntityExtractor
from .extraction.resolver import resolve_entities
from .graph.builder import build_graph
from .community.detector import detect_communities
from .community.summarizer import CommunitySummarizer
from .embedding.embedder import Embedder

logger = get_logger(__name__)


class IndexingPipeline:
    def __init__(self, config):
        self.config = config
        self.llm = LLMAdapter(config)
        self.store = IndexStore(config.index_dir)

    def run(self, force_rebuild: bool = False) -> None:
        if not force_rebuild and self.store.index_exists():
            logger.info("Index already exists. Use --force to rebuild.")
            return

        config = self.config
        logger.info(f"Provider: {config.llm_provider} | Model: {config.extraction_model}")

        logger.info("Stage 1/8: Loading documents ...")
        documents = load_documents(config.input_dir)
        if not documents:
            raise RuntimeError(f"No documents found in {config.input_dir}")

        logger.info("Stage 2/8: Chunking documents ...")
        chunks = chunk_documents(documents, config.chunk_size, config.chunk_overlap)
        self.store.save_chunks(chunks)

        logger.info(f"Stage 3/8: Extracting entities ({config.extraction_model}) ...")
        extractor = EntityExtractor(self.llm, config)
        entities, relationships = extractor.extract_all(chunks)

        logger.info("Stage 4/8: Resolving entities ...")
        entities, relationships, _ = resolve_entities(entities, relationships)
        self.store.save_entities(entities)
        self.store.save_relationships(relationships)

        logger.info("Stage 5/8: Building knowledge graph ...")
        graph = build_graph(entities, relationships)
        self.store.save_graph(graph)

        logger.info("Stage 6/8: Detecting communities (Leiden) ...")
        communities = detect_communities(graph, config.leiden_resolution)
        self.store.save_communities(communities)

        logger.info(f"Stage 7/8: Summarizing communities ({config.summarization_model}) ...")
        summarizer = CommunitySummarizer(self.llm, config)
        summaries = summarizer.summarize_all(communities, entities, relationships)
        self.store.save_community_summaries(summaries)

        logger.info("Stage 8/8: Embedding entities and communities ...")
        embedder = Embedder(config.embedding_model)
        records, matrix = embedder.embed_all(entities, summaries)
        self.store.save_embeddings(records, matrix)

        logger.info("Index complete. Artifacts saved to: " + str(config.index_dir))
