from anthropic import Anthropic

from . import config

_client = Anthropic(api_key=config.ANTHROPIC_API_KEY)

SYSTEM_PROMPT = (
    "You are a document assistant. Answer the user's question using ONLY "
    "the provided context. Every claim must be traceable to the context. "
    "If the context does not contain the answer, say so plainly instead "
    "of guessing. When you use a piece of context, mention which source "
    "file it came from."
)


def build_context_block(chunks: list[dict]) -> str:
    parts = []
    for i, chunk in enumerate(chunks, start=1):
        parts.append(f"[Source {i}: {chunk['source']}]\n{chunk['text']}")
    return "\n\n".join(parts)


def generate_answer(question: str, chunks: list[dict]) -> str:
    if not chunks:
        return "I don't have any indexed documents to search yet. Upload a file first."

    context_block = build_context_block(chunks)
    user_message = (
        f"Context:\n{context_block}\n\n"
        f"Question: {question}\n\n"
        "Answer using only the context above, and cite the source file(s) you used."
    )

    response = _client.messages.create(
        model=config.CLAUDE_MODEL,
        max_tokens=1000,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_message}],
    )
    return response.content[0].text
