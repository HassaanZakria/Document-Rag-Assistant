from pathlib import Path
from dotenv import load_dotenv
import os

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

DATA_DIR = BASE_DIR / "data" / "uploads"
VECTORSTORE_DIR = BASE_DIR / "vectorstore"
DATA_DIR.mkdir(parents=True, exist_ok=True)
VECTORSTORE_DIR.mkdir(parents=True, exist_ok=True)

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")

# Embeddings come from OpenAI (Anthropic doesn't offer an embeddings
# endpoint); generation comes from Claude. Mixing providers like this
# is common in production RAG stacks.
EMBEDDING_MODEL = "text-embedding-3-small"
CLAUDE_MODEL = "claude-sonnet-5"

CHUNK_SIZE_TOKENS = 400
CHUNK_OVERLAP_TOKENS = 60
TOP_K = 4

# Cosine similarity floor below which we tell the user we found nothing
# relevant, instead of letting the model improvise an answer.
SIMILARITY_THRESHOLD = 0.25

COLLECTION_NAME = "documents"
