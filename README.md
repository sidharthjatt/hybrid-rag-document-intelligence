# Hybrid RAG Document Intelligence

Upload PDF documents and ask questions about them. Answers are written only from the uploaded text and list the file and pages they were drawn from. When the documents do not contain the answer, the system says so.

**Live demo:** https://hybrid-rag-document-intelligence.streamlit.app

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
| Deployment | Docker Compose, with a Streamlit demo |

## Run it

Get an API key from [console.groq.com](https://console.groq.com) and add it to a new `.env` file:

```bash
cp .env.example .env        # add your key to this file
```

**Streamlit.** Runs without Docker or a database server:

```bash
pip install -r requirements.txt
streamlit run app.py
```

**Docker Compose.** Runs the API, the chat page and a Qdrant server:

```bash
docker compose up --build
```

Open http://localhost:8000, upload a PDF and ask a question.

## Evaluation

The sample document is the paper *Attention Is All You Need*. There are three checks:

- **Refusal:** five questions that the paper does not answer must be refused.
- **Retrieval:** for twenty questions with known answers, hit rate at 5 is how often a chunk holding the evidence is retrieved, and mean reciprocal rank is how high it is placed.
- **Answers:** RAGAS scores the same twenty for faithfulness, answer relevancy and context recall. The judge, Qwen 3.8 27B, is a different model from the one that writes the answers.

```bash
pip install -r requirements-eval.txt
python eval.py --fresh
```

The evaluation uses an in-memory database, so it does not need Docker. If a rate limit stops it, run `python eval.py` to continue.

| Measure | Result |
|---|---|
| Questions scored | 20 of 20 |
| Unanswerable questions refused | 5/5 |
| Hit rate at 5 | 0.9 |
| Mean reciprocal rank | 0.75 |
| Faithfulness | 0.96 |
| Answer relevancy | 0.93 |
| Context recall | 0.9 |

## Files

| File | Purpose |
|---|---|
| `rag.py` | PDF reading, chunking, indexing, search and answering |
| `api.py` | Upload and question endpoints |
| `app.py` | Streamlit page for the demo |
| `eval.py` | Evaluation questions and scoring |
| `static/index.html` | Chat page |

## Limitations

- Scanned PDFs are not supported because there is no OCR.
- Each question is answered on its own; there is no chat memory.
- The evaluation covers one paper, so the scores say little about other kinds of document.
- The Streamlit demo keeps documents in memory for one session and allows ten questions per visit.
