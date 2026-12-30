"""Streamlit page for the live demo. Each visitor gets a private in-memory index."""

import tempfile
from pathlib import Path

import streamlit as st
from groq import RateLimitError
from pypdf.errors import PyPdfError
from qdrant_client import QdrantClient

from rag import answer_question, index_pdf

SAMPLE = Path(__file__).parent / "data" / "attention-is-all-you-need.pdf"
MAX_QUESTIONS = 10

st.set_page_config(page_title="Hybrid RAG Document Intelligence", page_icon="📄")
st.title("Hybrid RAG Document Intelligence")
st.write("Ask questions about a PDF. Answers come only from the document, with page sources.")

state = st.session_state
if "client" not in state:
    state.client = QdrantClient(":memory:")
    state.documents = {}
    state.messages = []


def add_document(path, name):
    with st.spinner(f"Indexing {name}..."):
        try:
            count = index_pdf(state.client, str(path), name)
        except PyPdfError:
            count = 0
    if count:
        state.documents[name] = count
    else:
        st.error(f"No readable text in {name}. Scanned PDFs are not supported.")


with st.sidebar:
    st.header("Documents")
    if st.button("Use the sample paper"):
        add_document(SAMPLE, SAMPLE.name)
    upload = st.file_uploader("Or upload a PDF (up to 10 MB)", type="pdf")
    if upload and upload.name not in state.documents:
        with tempfile.NamedTemporaryFile(suffix=".pdf") as tmp:
            tmp.write(upload.getvalue())
            tmp.flush()
            add_document(tmp.name, upload.name)
    for name, count in state.documents.items():
        st.write(f"✓ {name} ({count} chunks)")
    st.caption(
        "Files stay in memory for this session only. Questions and matching passages "
        "are sent to Groq to write the answer, so do not upload confidential files."
    )

for message in state.messages:
    with st.chat_message(message["role"]):
        st.write(message["text"])
        if message.get("sources"):
            st.caption(message["sources"])

if not state.documents:
    st.info("Start with the sample paper or upload a PDF from the sidebar.")
    st.stop()

asked = sum(message["role"] == "user" for message in state.messages)
if asked >= MAX_QUESTIONS:
    st.info(f"The demo is limited to {MAX_QUESTIONS} questions per visit.")
    st.stop()

if question := st.chat_input("Ask a question about your documents", max_chars=500):
    state.messages.append({"role": "user", "text": question})
    reply = {"role": "assistant"}
    with st.spinner("Searching..."):
        try:
            result = answer_question(state.client, question)
            reply["text"] = result["answer"]
            reply["sources"] = ", ".join(
                f"{source['file']} p.{source['page']}" for source in result["sources"]
            )
        except RateLimitError:
            reply["text"] = "The free LLM quota for this demo is used up. Please try again later."
    state.messages.append(reply)
    st.rerun()
