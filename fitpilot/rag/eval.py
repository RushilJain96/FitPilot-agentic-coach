"""Retrieval evaluation: does the right source come back for typical coaching questions?

Each question lists the documents that answer it (judged by hand when the knowledge base was
written). Metrics are at document level, after MMR:
  * hit@k - share of questions with at least one relevant document in the top k
  * MRR   - mean of 1 / rank of the first relevant document (0 if none in the top k)
"""
from __future__ import annotations

import json
from pathlib import Path

from fitpilot.core.config import ROOT
from fitpilot.rag.store import Retriever

QUESTIONS_FILE = ROOT / "eval" / "rag_questions.json"


def load_questions(path: Path = QUESTIONS_FILE) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))


def evaluate(retriever: Retriever, questions: list[dict], k: int = 5) -> dict:
    rows, hits1, hits3, hitk, rr = [], 0, 0, 0, 0.0
    for q in questions:
        docs: list[str] = []
        for h in retriever.search(q["question"], k=k):
            if h.source_id not in docs:
                docs.append(h.source_id)
        rank = next((i + 1 for i, d in enumerate(docs) if d in q["relevant"]), None)
        hits1 += rank == 1
        hits3 += bool(rank and rank <= 3)
        hitk += rank is not None
        rr += 1 / rank if rank else 0.0
        rows.append({"question": q["question"], "relevant": q["relevant"], "retrieved": docs, "rank": rank})
    n = len(questions)
    return {"mode": retriever.mode, "k": k, "n": n, "hit@1": round(hits1 / n, 3), "hit@3": round(hits3 / n, 3),
            f"hit@{k}": round(hitk / n, 3), "mrr": round(rr / n, 3), "rows": rows}
