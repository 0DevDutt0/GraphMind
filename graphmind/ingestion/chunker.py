from dataclasses import dataclass, field

from .loader import Document
from ..utils import get_logger

logger = get_logger(__name__)


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    text: str
    start_char: int
    end_char: int
    metadata: dict = field(default_factory=dict)


def chunk_documents(
    documents: list[Document],
    chunk_size: int = 600,
    overlap: int = 100,
) -> list[Chunk]:
    # chunk_size and overlap are in approximate tokens (1 token ≈ 4 chars)
    size_chars = chunk_size * 4
    overlap_chars = overlap * 4

    chunks: list[Chunk] = []
    for doc in documents:
        text = doc.text
        start = 0
        while start < len(text):
            end = min(start + size_chars, len(text))

            # Try to break at a sentence boundary if not at document end
            if end < len(text):
                for sep in ("\n\n", "\n", ". ", " "):
                    boundary = text.rfind(sep, start + size_chars // 2, end)
                    if boundary != -1:
                        end = boundary + len(sep)
                        break

            chunk_text = text[start:end].strip()
            if chunk_text:
                chunk_id = f"chunk-{len(chunks) + 1:05d}"
                chunks.append(Chunk(
                    chunk_id=chunk_id,
                    doc_id=doc.doc_id,
                    text=chunk_text,
                    start_char=start,
                    end_char=end,
                    metadata={**doc.metadata, "source": doc.source},
                ))

            if end >= len(text):
                break
            start = max(start + 1, end - overlap_chars)

    logger.info(f"Total chunks created: {len(chunks)}")
    return chunks
