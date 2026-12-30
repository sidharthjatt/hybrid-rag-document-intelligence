"""Core RAG pipeline: read a PDF, chunk it, index it, search it, answer from it."""

import os
import re
import unicodedata
import uuid

from dotenv import load_dotenv
from fastembed import SparseTextEmbedding, TextEmbedding
from groq import Groq
from pypdf import PdfReader
from qdrant_client import models

load_dotenv()

COLLECTION = "documents"
LLM_MODEL = "openai/gpt-oss-120b"
CHUNK_SIZE = 800          # characters
MIN_CONFIDENCE = 0.5      # below this similarity the LLM is not called at all
NOT_FOUND = "I couldn't find this in the uploaded documents."

dense_model = TextEmbedding(model_name="BAAI/bge-small-en-v1.5")
sparse_model = SparseTextEmbedding(model_name="Qdrant/bm25")
llm = Groq(api_key=os.getenv("GROQ_API_KEY"))


def load_pdf(path):
    """Return a list of (page_number, text), skipping pages with no text."""
    pages = []
    for number, page in enumerate(PdfReader(path).pages, start=1):
        # NFKC turns PDF ligatures back into plain letters, so "first" is searchable.
        text = unicodedata.normalize("NFKC", page.extract_text() or "")
        text = re.sub(r"\s+", " ", text).strip()
        if text:
            pages.append((number, text))
    return pages


def chunk_pages(pages):
    """Group sentences into chunks of about CHUNK_SIZE characters.

    Each chunk starts with the last sentence of the previous one, so an idea
    that crosses a chunk boundary is not lost.
    """
    chunks = []
    for page, text in pages:
        sentences = []
        for sentence in re.split(r"(?<=[.!?])\s+", text):
            # Tables and formulas can produce one huge "sentence"; cut it up.
            sentences += [sentence[i:i + CHUNK_SIZE] for i in range(0, len(sentence), CHUNK_SIZE)]

        current = []
        for sentence in sentences:
            if current and len(" ".join(current + [sentence])) > CHUNK_SIZE:
                chunks.append({"text": " ".join(current), "page": page})
                overlap = current[-1]
                current = [overlap] if len(overlap) + len(sentence) < CHUNK_SIZE else []
            current.append(sentence)
        if current:
            chunks.append({"text": " ".join(current), "page": page})
    return chunks


def to_sparse(embedding):
    return models.SparseVector(
        indices=embedding.indices.tolist(), values=embedding.values.tolist()
    )


def index_pdf(client, path, source):
    """Index one PDF. Uploading the same file name again replaces the old version."""
    chunks = chunk_pages(load_pdf(path))
    if not chunks:
        return 0

    texts = [chunk["text"] for chunk in chunks]
    dense = [vector.tolist() for vector in dense_model.embed(texts, batch_size=16)]
    sparse = [to_sparse(vector) for vector in sparse_model.embed(texts)]

    if not client.collection_exists(COLLECTION):
        client.create_collection(
            COLLECTION,
            vectors_config={
                "dense": models.VectorParams(size=len(dense[0]), distance=models.Distance.COSINE)
            },
            # BM25 needs IDF so that rare words count more than common ones.
            sparse_vectors_config={
                "sparse": models.SparseVectorParams(modifier=models.Modifier.IDF)
            },
        )

    same_file = models.Filter(
        must=[models.FieldCondition(key="source", match=models.MatchValue(value=source))]
    )
    client.delete(COLLECTION, points_selector=models.FilterSelector(filter=same_file))
    client.upsert(
        COLLECTION,
        points=[
            models.PointStruct(
                id=str(uuid.uuid4()),
                vector={"dense": d, "sparse": s},
                payload={**chunk, "source": source},
            )
            for chunk, d, s in zip(chunks, dense, sparse)
        ],
    )
    return len(chunks)


def search(client, question, top_k=5):
    """Hybrid search. Returns the best chunks and the top semantic similarity."""
    dense = next(iter(dense_model.query_embed(
        f"Represent this sentence for searching relevant passages: {question}"
    ))).tolist()
    sparse = to_sparse(next(iter(sparse_model.query_embed(question))))

    chunks = client.query_points(
        COLLECTION,
        prefetch=[
            models.Prefetch(query=dense, using="dense", limit=10),
            models.Prefetch(query=sparse, using="sparse", limit=10),
        ],
        query=models.FusionQuery(fusion=models.Fusion.RRF),
        limit=top_k,
    ).points

    # RRF scores only reflect rank, so confidence comes from cosine similarity.
    best = client.query_points(COLLECTION, query=dense, using="dense", limit=1).points
    return chunks, best[0].score if best else 0.0


def generate(question, context):
    rules = f"""Answer the question using only the context you are given.

- Use only facts stated in the context. Do not add outside knowledge.
- Answer in 1 to 4 clear sentences.
- Reply in English. Only if the question itself is in another language, reply in that language.
- If the context does not contain the answer, reply with exactly: {NOT_FOUND}"""
    response = llm.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": rules},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
        ],
        temperature=0,
    )
    return response.choices[0].message.content.strip()


def answer_question(client, question):
    chunks, confidence = search(client, question)
    contexts = [chunk.payload["text"] for chunk in chunks]

    answer = NOT_FOUND
    if confidence >= MIN_CONFIDENCE:
        answer = generate(question, "\n\n---\n\n".join(contexts))
    # Models sometimes return a curly apostrophe, so compare without it.
    answered = NOT_FOUND not in answer.replace("\u2019", "'")

    sources = []
    if answered:
        sources = sorted({(c.payload["source"], c.payload["page"]) for c in chunks})
    return {
        "answer": answer,
        "answered": answered,
        "confidence": confidence,
        "contexts": contexts,
        "sources": [{"file": file, "page": page} for file, page in sources],
    }
