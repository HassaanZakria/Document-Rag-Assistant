from pathlib import Path
import uuid

import tiktoken
from pypdf import PdfReader
from docx import Document as DocxDocument
import chromadb
from openai import OpenAI

from . import config

_encoding = tiktoken.get_encoding("cl100k_base")
_openai_client = OpenAI(api_key=config.OPENAI_API_KEY)
_chroma_client = chromadb.PersistentClient(path=str(config.VECTORSTORE_DIR))


def load_text(file_path: Path) -> str:
    """Extract raw text from a PDF, DOCX, or TXT file."""
    suffix = file_path.suffix.lower()
    if suffix == ".pdf":
        reader = PdfReader(str(file_path))
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    if suffix == ".docx":
        doc = DocxDocument(str(file_path))
        return "\n".join(p.text for p in doc.paragraphs)
    if suffix == ".txt":
        return file_path.read_text(encoding="utf-8", errors="ignore")
    raise ValueError(f"Unsupported file type: {suffix}")


def chunk_text(
    text: str,
    chunk_size: int = config.CHUNK_SIZE_TOKENS,
    overlap: int = config.CHUNK_OVERLAP_TOKENS,
) -> list[str]:
    """Split text into overlapping chunks sized by token count, so each
    chunk stays comfortably within the embedding model's context window
    regardless of how dense the source text is."""
    tokens = _encoding.encode(text)
    chunks = []
    start = 0
    while start < len(tokens):
        end = min(start + chunk_size, len(tokens))
        chunks.append(_encoding.decode(tokens[start:end]))
        if end == len(tokens):
            break
        start = end - overlap
    return [c.strip() for c in chunks if c.strip()]


def embed_chunks(chunks: list[str]) -> list[list[float]]:
    """Get OpenAI embeddings for a batch of text chunks."""
    response = _openai_client.embeddings.create(
        model=config.EMBEDDING_MODEL,
        input=chunks,
    )
    return [item.embedding for item in response.data]


def ingest_file(file_path: Path) -> int:
    """Run the full pipeline for one file: load -> chunk -> embed -> store.
    Returns the number of chunks stored."""
    text = load_text(file_path)
    if not text.strip():
        return 0

    chunks = chunk_text(text)
    if not chunks:
        return 0

    embeddings = embed_chunks(chunks)
    collection = _chroma_client.get_or_create_collection(config.COLLECTION_NAME)

    collection.add(
        ids=[str(uuid.uuid4()) for _ in chunks],
        embeddings=embeddings,
        documents=chunks,
        metadatas=[
            {"source": file_path.name, "chunk_index": i} for i in range(len(chunks))
        ],
    )
    return len(chunks)


def reset_collection() -> None:
    """Delete the existing collection, e.g. to start over with fresh docs."""
    try:
        _chroma_client.delete_collection(config.COLLECTION_NAME)
    except Exception:
        pass
