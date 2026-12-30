"""FastAPI backend: upload PDFs, ask questions, serve the chat page."""

import json
import os
import tempfile
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.staticfiles import StaticFiles
from groq import RateLimitError
from pydantic import BaseModel
from pypdf.errors import PyPdfError
from qdrant_client import QdrantClient

from rag import COLLECTION, answer_question, index_pdf

BASE_DIR = Path(__file__).parent

app = FastAPI(title="Hybrid RAG Document Intelligence")
client = QdrantClient(url=os.getenv("QDRANT_URL", "http://localhost:6333"))


class Question(BaseModel):
    question: str


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/upload")
def upload(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(400, "Only PDF files are supported.")

    with tempfile.NamedTemporaryFile(suffix=".pdf") as tmp:
        tmp.write(file.file.read())
        tmp.flush()
        try:
            count = index_pdf(client, tmp.name, file.filename)
        except PyPdfError:
            raise HTTPException(400, "This file could not be read as a PDF.")

    if count == 0:
        raise HTTPException(400, "No text found. The PDF may be a scanned image.")
    return {"filename": file.filename, "chunks": count}


@app.post("/ask")
def ask(body: Question):
    question = body.question.strip()
    if not question:
        raise HTTPException(400, "The question is empty.")
    if not client.collection_exists(COLLECTION):
        raise HTTPException(400, "Upload a PDF first.")

    try:
        result = answer_question(client, question)
    except RateLimitError:
        raise HTTPException(429, "The LLM rate limit was reached. Try again later.")
    result.pop("contexts")
    return result


@app.get("/eval-summary")
def eval_summary():
    """Scores saved by the last run of eval.py."""
    path = BASE_DIR / "eval_summary.json"
    return json.loads(path.read_text()) if path.exists() else {}


app.mount("/", StaticFiles(directory=BASE_DIR / "static", html=True))
