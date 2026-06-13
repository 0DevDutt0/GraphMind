from dataclasses import dataclass, field
from pathlib import Path
import os
from dotenv import load_dotenv

load_dotenv()


@dataclass
class Config:
    # Paths
    input_dir: Path = field(default_factory=lambda: Path("data/input"))
    index_dir: Path = field(default_factory=lambda: Path("data/index"))

    # LLM provider: "groq" | "mistral" | "anthropic"
    llm_provider: str = field(
        default_factory=lambda: os.getenv("LLM_PROVIDER", "groq")
    )

    # Model names — defaults are set per provider in __post_init__
    extraction_model: str = ""
    summarization_model: str = ""
    answer_model: str = ""

    # Chunking
    chunk_size: int = 600
    chunk_overlap: int = 100

    # Extraction
    max_entities_per_chunk: int = 20
    entity_types: list = field(default_factory=lambda: [
        "PERSON", "ORGANIZATION", "LOCATION", "CONCEPT", "EVENT", "PRODUCT"
    ])

    # Community detection
    leiden_resolution: float = 1.0

    # Embedding
    embedding_model: str = "all-MiniLM-L6-v2"

    # Query
    local_search_max_hops: int = 2
    local_search_top_k_entities: int = 10
    global_search_top_k_communities: int = 20
    max_context_tokens: int = 8000

    # Rate limiting (requests per minute)
    requests_per_minute: int = 30
    max_retries: int = 3
    retry_base_delay: float = 2.0

    def __post_init__(self):
        # Set default model names based on provider if not overridden
        _defaults = {
            "groq": {
                "extraction_model": "llama-3.3-70b-versatile",
                "summarization_model": "llama-3.3-70b-versatile",
                "answer_model": "llama-3.3-70b-versatile",
            },
            "mistral": {
                "extraction_model": "mistral-small-latest",
                "summarization_model": "mistral-small-latest",
                "answer_model": "mistral-small-latest",
            },
            "anthropic": {
                "extraction_model": "claude-haiku-4-5-20251001",
                "summarization_model": "claude-sonnet-4-6",
                "answer_model": "claude-sonnet-4-6",
            },
        }
        provider_defaults = _defaults.get(self.llm_provider, _defaults["groq"])
        if not self.extraction_model:
            self.extraction_model = provider_defaults["extraction_model"]
        if not self.summarization_model:
            self.summarization_model = provider_defaults["summarization_model"]
        if not self.answer_model:
            self.answer_model = provider_defaults["answer_model"]

    # --- API key helpers ---

    @property
    def groq_api_key(self) -> str:
        key = os.getenv("GROQ_API_KEY", "")
        if not key:
            raise EnvironmentError("GROQ_API_KEY not set in .env")
        return key

    @property
    def mistral_api_key(self) -> str:
        key = os.getenv("MISTRAL_API_KEY", "")
        if not key:
            raise EnvironmentError("MISTRAL_API_KEY not set in .env")
        return key

    @property
    def anthropic_api_key(self) -> str:
        key = os.getenv("ANTHROPIC_API_KEY", "")
        if not key:
            raise EnvironmentError("ANTHROPIC_API_KEY not set in .env")
        return key

    def active_api_key(self) -> str:
        return getattr(self, f"{self.llm_provider}_api_key")
