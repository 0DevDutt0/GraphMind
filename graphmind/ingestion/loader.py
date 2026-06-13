from dataclasses import dataclass, field
from pathlib import Path

from ..utils import get_logger

logger = get_logger(__name__)


@dataclass
class Document:
    doc_id: str
    source: str
    text: str
    metadata: dict = field(default_factory=dict)


def _load_txt(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def _load_pdf(path: Path) -> str:
    try:
        from pypdf import PdfReader
    except ImportError:
        raise ImportError("pypdf is required for PDF loading: pip install pypdf")
    reader = PdfReader(str(path))
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n".join(pages)


def load_documents(input_dir: Path) -> list[Document]:
    input_dir = Path(input_dir)
    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")

    documents: list[Document] = []
    supported = {".txt", ".md", ".pdf"}

    for path in sorted(input_dir.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in supported:
            continue
        try:
            if path.suffix.lower() == ".pdf":
                text = _load_pdf(path)
            else:
                text = _load_txt(path)
            text = text.strip()
            if not text:
                logger.warning(f"Skipping empty file: {path}")
                continue
            doc_id = f"doc-{len(documents) + 1:04d}"
            documents.append(Document(
                doc_id=doc_id,
                source=str(path),
                text=text,
                metadata={"filename": path.name, "suffix": path.suffix},
            ))
            logger.info(f"Loaded: {path.name} ({len(text)} chars)")
        except Exception as e:
            logger.error(f"Failed to load {path}: {e}")

    logger.info(f"Total documents loaded: {len(documents)}")
    return documents
