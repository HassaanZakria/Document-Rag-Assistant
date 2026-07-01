import sys
from pathlib import Path

# Ensure the backend package is importable regardless of the working
# directory Streamlit was launched from.
sys.path.append(str(Path(__file__).resolve().parent))

import streamlit as st
from backend import config
from backend.ingest import ingest_file, reset_collection
from backend.retrieve import retrieve, has_relevant_context
from backend.generate import generate_answer

st.set_page_config(page_title="Document RAG Assistant", page_icon="📄", layout="wide")
st.title("Document RAG Assistant")
st.caption("Upload documents, then ask questions grounded in their content.")

if "messages" not in st.session_state:
    st.session_state.messages = []


def render_sources(chunks: list[dict]) -> None:
    with st.expander("Retrieved context"):
        for c in chunks:
            st.markdown(f"**{c['source']}** — similarity {c['similarity']:.2f}")
            preview = c["text"][:400] + ("..." if len(c["text"]) > 400 else "")
            st.text(preview)


with st.sidebar:
    st.header("Documents")

    if not config.OPENAI_API_KEY or not config.ANTHROPIC_API_KEY:
        st.warning("Set OPENAI_API_KEY and ANTHROPIC_API_KEY in your .env file.")

    uploaded_files = st.file_uploader(
        "Upload PDF, DOCX, or TXT files",
        type=["pdf", "docx", "txt"],
        accept_multiple_files=True,
    )

    if st.button("Ingest uploaded files", disabled=not uploaded_files):
        with st.spinner("Chunking and embedding..."):
            total_chunks = 0
            for f in uploaded_files:
                dest = config.DATA_DIR / f.name
                dest.write_bytes(f.getbuffer())
                total_chunks += ingest_file(dest)
            st.success(f"Indexed {total_chunks} chunks from {len(uploaded_files)} file(s).")

    if st.button("Clear all indexed documents"):
        reset_collection()
        st.session_state.messages = []
        st.success("Vector store cleared.")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and msg.get("sources"):
            render_sources(msg["sources"])

question = st.chat_input("Ask a question about your documents...")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Retrieving and thinking..."):
            chunks = retrieve(question)
            if not has_relevant_context(chunks):
                answer = "I couldn't find relevant content in your documents for that question."
            else:
                answer = generate_answer(question, chunks)
            st.markdown(answer)
            if chunks:
                render_sources(chunks)

    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "sources": chunks}
    )
