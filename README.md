# Hybrid RAG Document Intelligence

Upload PDF documents and ask questions about them. Answers are written only from the uploaded text and list the file and pages they were drawn from. When the documents do not contain the answer, the system says so.

## How it works

```mermaid
graph LR
    A[PDF] --> B[Text and chunks]
    B --> C[Dense and BM25 vectors]
    C --> D[(Qdrant)]
    Q[Question] --> E[Hybrid search]
    D --> E
    E --> F{Similar enough?}
    F -->|No| G[Not found]
    F -->|Yes| H[LLM answer with sources]
```

**Chunking.** Text is split into sentences and grouped into chunks of up to 800 characters. Where it fits, the last sentence of a chunk is repeated at the start of the next, so an idea that crosses a boundary is kept.

**Hybrid search.** Dense vectors find passages with a similar meaning. BM25 finds exact terms such as names, numbers and abbreviations. Reciprocal Rank Fusion combines the two rankings, and the top five chunks go to the LLM.

**Refusal.** There are two checks. If the best semantic match is below a similarity of 0.5, the LLM is not called. If it is called, it must return a fixed "not found" reply when the context has no answer.

## Tech stack

| Part | Tool |
|---|---|
| API | FastAPI |
| Vector database | Qdrant |
| Dense embeddings | BAAI/bge-small-en-v1.5 through fastembed |
| Sparse embeddings | BM25 through fastembed |
| LLM | gpt-oss-120b on Groq |
| Evaluation | RAGAS |
| Deployment | Docker Compose |

## Run it

Get an API key from [console.groq.com](https://console.groq.com), then:

```bash
cp .env.example .env        # add your key to this file
docker compose up --build
```

Open http://localhost:8000, upload a PDF and ask a question.

## Evaluation

The sample document is the paper *Attention Is All You Need*. Twenty questions with known answers are scored with RAGAS on faithfulness, answer relevancy, context precision and context recall. Five more questions that the paper does not answer test whether the system refuses.

```bash
pip install -r requirements-eval.txt
python eval.py --fresh
```

The evaluation uses an in-memory database, so it does not need Docker. If a rate limit stops it, run `python eval.py` to continue.

| Metric | Score |
|---|---|
| Faithfulness | 1.0 |
| Answer relevancy | 0.91 |
| Context precision | 0.83 |
| Context recall | 1.0 |

These are averages over the 10 of 20 questions scored so far; the Groq daily request limit was reached before the rest could be scored. All 5 of the 5 unanswerable questions were refused.

## Files

| File | Purpose |
|---|---|
| `rag.py` | PDF reading, chunking, indexing, search and answering |
| `api.py` | Upload and question endpoints |
| `eval.py` | Evaluation questions and scoring |
| `static/index.html` | Chat page |

## Limitations

- Scanned PDFs are not supported because there is no OCR.
- Each question is answered on its own; there is no chat memory.
- The judge in the evaluation is the same LLM that writes the answers, so the scores may be generous.
