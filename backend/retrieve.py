import chromadb
from openai import OpenAI

from . import config

_openai_client = OpenAI(api_key=config.OPENAI_API_KEY)
_chroma_client = chromadb.PersistentClient(path=str(config.VECTORSTORE_DIR))


def embed_query(query: str) -> list[float]:
    response = _openai_client.embeddings.create(
        model=config.EMBEDDING_MODEL,
        input=[query],
    )
    return response.data[0].embedding


def retrieve(query: str, top_k: int = config.TOP_K) -> list[dict]:
    """Return the top_k most similar chunks. Returns an empty list if no
    documents have been ingested yet, instead of raising."""
    try:
        collection = _chroma_client.get_collection(config.COLLECTION_NAME)
    except Exception:
        return []

    query_embedding = embed_query(query)
    results = collection.query(query_embeddings=[query_embedding], n_results=top_k)

    if not results["documents"] or not results["documents"][0]:
        return []

    chunks = []
    for doc, meta, distance in zip(
        results["documents"][0], results["metadatas"][0], results["distances"][0]
    ):
        # Chroma returns cosine distance; convert to a similarity score.
        similarity = 1 - distance
        chunks.append({"text": doc, "source": meta["source"], "similarity": similarity})
    return chunks


def has_relevant_context(
    chunks: list[dict], threshold: float = config.SIMILARITY_THRESHOLD
) -> bool:
    return any(c["similarity"] >= threshold for c in chunks)
