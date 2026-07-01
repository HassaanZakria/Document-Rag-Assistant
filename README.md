# Document RAG Assistant

A retrieval-augmented generation (RAG) app: upload documents, and ask questions that get answered using only the content of those documents — with the retrieved source chunks shown alongside every answer.

## Architecture

**Ingestion pipeline**
1. Upload a PDF, DOCX, or TXT file
2. Split into ~400-token overlapping chunks (`tiktoken`, so chunk size is controlled precisely, not just by character count)
3. Embed each chunk with OpenAI's `text-embedding-3-small`
4. Store the embeddings + text + source metadata in a local Chroma vector store

**Query pipeline**
1. Embed the user's question with the same OpenAI embedding model
2. Retrieve the top-k most similar chunks from Chroma
3. If the best match is below a similarity threshold, tell the user no relevant content was found instead of letting the model guess
4. Otherwise, pass the retrieved chunks + question to Claude, which is instructed to answer only from that context and cite its sources

## Why this stack

- **OpenAI embeddings + Claude generation**: Anthropic doesn't offer an embeddings endpoint, so pairing OpenAI's embedding model with Claude for generation is a standard, deliberate choice in production RAG systems — not an oversight.
- **Chroma**: file-based, zero extra infrastructure to run locally. Swap for Pinecone or Qdrant if you want a managed vector DB for a deployed version.
- **Streamlit**: fastest path to a working, deployable chat UI with file upload built in.
- **Token-based chunking**: chunk size is measured in tokens (not characters), so chunks stay a predictable size for the embedding model regardless of how dense the source text is.

## Setup (Windows / PowerShell)

```powershell
# From the project root
py -m venv venv
venv\Scripts\Activate.ps1
pip install -r requirements.txt

copy .env.example .env
# then open .env and add your OPENAI_API_KEY and ANTHROPIC_API_KEY
```

> If PowerShell blocks the activation script, run this once as admin: `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser`

## Setup (macOS / Linux)

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

cp .env.example .env
# then edit .env and add your API keys
```

## Run

Always run from the project root, so the relative paths in `config.py` resolve correctly:

```bash
streamlit run app.py
```

This opens the chat UI in your browser. Upload a document from the sidebar, click **Ingest uploaded files**, then ask questions in the chat box.

## Evaluate

After ingesting real documents, edit `eval/eval_questions.json` with a few real questions and keywords you'd expect in a correct answer, then run:

```bash
python eval/run_eval.py
```

This is a fast sanity check, not a full RAG evaluation suite — it flags obvious regressions in retrieval or generation quality after you change chunking, prompts, or models.


## Deployment

**Streamlit Community Cloud** (simplest, free):
1. Push this repo to GitHub
2. Connect it at [share.streamlit.io](https://share.streamlit.io)
3. Add `OPENAI_API_KEY` and `ANTHROPIC_API_KEY` as app secrets in the Streamlit dashboard
4. Deploy — `app.py` is the entry point

Note: the vector store resets on redeploy since it isn't persisted across Streamlit Cloud's ephemeral filesystem — fine for a demo, but for a persistent deployed instance, point `VECTORSTORE_DIR` at a managed vector DB (Pinecone/Qdrant Cloud) instead of local Chroma.

## Possible extensions

- Reranking retrieved chunks with a cross-encoder before passing them to Claude
- Hybrid search (BM25 + embeddings) for queries with exact keyword matches
- Streaming responses instead of waiting for the full Claude reply
- Per-user document collections instead of one shared collection
- Swap Chroma for Pinecone/Qdrant for a cloud-persisted deployment
