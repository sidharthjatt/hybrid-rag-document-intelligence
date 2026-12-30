"""Evaluate the pipeline on the sample paper in data/.

1. Answerable questions are scored with four RAGAS metrics.
2. Questions the paper does not answer check that the system refuses.

Each scored question is saved straight away, so a run stopped by a rate limit
continues where it left off. Use --fresh after changing the pipeline.
"""

import json
import sys
from pathlib import Path

import pandas as pd
from datasets import Dataset
from langchain_core.embeddings import Embeddings
from langchain_groq import ChatGroq
from qdrant_client import QdrantClient
from ragas import evaluate
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import AnswerRelevancy, context_precision, context_recall, faithfulness
from ragas.run_config import RunConfig

from rag import LLM_MODEL, answer_question, dense_model, index_pdf

PDF = "data/attention-is-all-you-need.pdf"
RESULTS = Path("eval_results.csv")
SUMMARY = Path("eval_summary.json")
METRICS = ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]

ANSWERABLE = [
    ("What is the Transformer model based on?",
     "The Transformer is a model architecture based entirely on attention mechanisms, dispensing with recurrence and convolutions entirely."),
    ("What BLEU score does the Transformer achieve on the WMT 2014 English-to-German translation task?",
     "The Transformer (big) model achieves a BLEU score of 28.4 on the WMT 2014 English-to-German translation task."),
    ("What BLEU score does the Transformer achieve on the WMT 2014 English-to-French translation task?",
     "The Transformer (big) model achieves a new single-model state-of-the-art BLEU score of 41.0 on the WMT 2014 English-to-French translation task."),
    ("How long did it take to train the big Transformer model?",
     "The big models were trained for 300,000 steps, which took 3.5 days on eight P100 GPUs."),
    ("What is self-attention?",
     "Self-attention, also called intra-attention, is an attention mechanism that relates different positions of a single sequence to compute a representation of that sequence."),
    ("How many identical layers does the encoder consist of?",
     "The encoder is composed of a stack of N = 6 identical layers."),
    ("How many identical layers does the decoder consist of?",
     "The decoder is also composed of a stack of N = 6 identical layers."),
    ("What are the two sub-layers in each encoder layer?",
     "Each encoder layer has two sub-layers: a multi-head self-attention mechanism and a simple, position-wise fully connected feed-forward network."),
    ("What is the dimensionality of the model (d_model) used in the base Transformer?",
     "The base model uses d_model = 512."),
    ("What formula is used for Scaled Dot-Product Attention?",
     "Attention(Q, K, V) = softmax(QK^T / sqrt(d_k)) V."),
    ("Why is the dot product scaled by 1 over square root of dk?",
     "For large values of dk, the dot products grow large in magnitude, pushing the softmax function into regions with extremely small gradients, so scaling by 1/sqrt(dk) counteracts this effect."),
    ("How many parallel attention heads does the Transformer use?",
     "The Transformer uses h = 8 parallel attention heads."),
    ("What are the dimensions dk and dv used for each attention head in the base model?",
     "dk = dv = d_model / h = 64."),
    ("What activation function is used in the position-wise feed-forward network?",
     "The feed-forward network uses a ReLU activation between two linear transformations: FFN(x) = max(0, xW1+b1)W2+b2."),
    ("What functions are used for positional encoding?",
     "Sine and cosine functions of different frequencies are used for positional encoding."),
    ("What optimizer was used to train the model?",
     "The Adam optimizer was used, with beta1=0.9, beta2=0.98, and epsilon=10^-9."),
    ("What regularization techniques were used during training?",
     "Residual dropout and label smoothing (with a value of 0.1) were used during training."),
    ("What dataset was used for the English-German translation training?",
     "The standard WMT 2014 English-German dataset, consisting of about 4.5 million sentence pairs, was used."),
    ("What hardware was used to train the models?",
     "The models were trained on one machine with 8 NVIDIA P100 GPUs."),
    ("What are the three ways attention is used in the Transformer model?",
     "The Transformer uses encoder-decoder attention, encoder self-attention, and decoder self-attention (masked to preserve the auto-regressive property)."),
]

UNANSWERABLE = [
    "What is the capital of Australia?",
    "How many parameters does GPT-3 have?",
    "What BLEU score does the Transformer achieve on English-to-Hindi translation?",
    "How much did it cost in dollars to train the Transformer?",
    "What accuracy does the Transformer reach on ImageNet?",
]


class LocalEmbeddings(Embeddings):
    """Lets RAGAS reuse the pipeline's own embedding model."""

    def embed_documents(self, texts):
        return [vector.tolist() for vector in dense_model.embed(texts)]

    def embed_query(self, text):
        return self.embed_documents([text])[0]


def score(judge, embeddings, question, truth, result):
    data = Dataset.from_dict({
        "question": [question],
        "answer": [result["answer"]],
        "contexts": [result["contexts"]],
        "ground_truth": [truth],
    })
    scores = evaluate(
        data,
        metrics=[faithfulness, AnswerRelevancy(strictness=1), context_precision, context_recall],
        llm=judge,
        embeddings=embeddings,
        run_config=RunConfig(timeout=300, max_workers=1),
    )
    return scores.to_pandas().iloc[0][METRICS].to_dict()


def main():
    if "--fresh" in sys.argv:
        RESULTS.unlink(missing_ok=True)
        SUMMARY.unlink(missing_ok=True)

    # In-memory database: no server needed, and uploaded documents cannot leak in.
    client = QdrantClient(":memory:")
    print(f"Indexed {index_pdf(client, PDF, Path(PDF).name)} chunks")

    judge = LangchainLLMWrapper(ChatGroq(model=LLM_MODEL, temperature=0))
    embeddings = LangchainEmbeddingsWrapper(LocalEmbeddings())
    rows = pd.read_csv(RESULTS).to_dict("records") if RESULTS.exists() else []
    done = {row["question"] for row in rows}

    for question, truth in ANSWERABLE:
        if question in done:
            continue
        result = answer_question(client, question)
        scores = score(judge, embeddings, question, truth, result)
        if any(pd.isna(value) for value in scores.values()):
            print(f"Not saved, scoring incomplete (run again): {question}")
            continue
        rows.append({
            "question": question, "answer": result["answer"], "ground_truth": truth,
            "confidence": result["confidence"], **scores,
        })
        pd.DataFrame(rows).to_csv(RESULTS, index=False)
        print(f"{question}  {scores}")

    refused = 0
    for question in UNANSWERABLE:
        result = answer_question(client, question)
        refused += not result["answered"]
        status = "answered" if result["answered"] else "refused"
        print(f"{status}  confidence={result['confidence']:.2f}  {question}")

    if not rows:
        sys.exit("No question was scored.")
    summary = {
        "questions_scored": len(rows),
        "questions_total": len(ANSWERABLE),
        **{name: round(float(pd.DataFrame(rows)[name].mean()), 2) for name in METRICS},
        "unanswerable_refused": f"{refused}/{len(UNANSWERABLE)}",
    }
    SUMMARY.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
