from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, List

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .chunking import TextChunk


class TfidfPolicyIndex:
    """A lightweight local retrieval index for policy chunks.

    This is not a replacement for OpenAI embeddings and Chroma in production.
    It exists so the repository can run without paid APIs and still demonstrate
    document chunking, retrieval, citations, and chatbot behavior.
    """

    def __init__(self, vectorizer: TfidfVectorizer | None = None):
        self.vectorizer = vectorizer or TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            ngram_range=(1, 2),
            min_df=1,
        )
        self.matrix = None
        self.chunks: list[TextChunk] = []

    def build(self, chunks: list[TextChunk]) -> "TfidfPolicyIndex":
        if not chunks:
            raise ValueError("Cannot build an index with zero chunks.")
        self.chunks = chunks
        self.matrix = self.vectorizer.fit_transform([c.text for c in chunks])
        return self

    def query(self, question: str, k: int = 4) -> list[dict]:
        if self.matrix is None or not self.chunks:
            raise ValueError("Index is empty. Build or load an index before querying.")
        if not question.strip():
            raise ValueError("Question cannot be empty.")
        query_vector = self.vectorizer.transform([question])
        scores = cosine_similarity(query_vector, self.matrix).ravel()
        top_indices = scores.argsort()[::-1][:k]
        results = []
        for idx in top_indices:
            chunk = self.chunks[int(idx)]
            results.append(
                {
                    "chunk_id": chunk.chunk_id,
                    "text": chunk.text,
                    "page": chunk.page,
                    "source": chunk.source,
                    "score": float(scores[int(idx)]),
                }
            )
        return results

    def save(self, index_dir: str | Path) -> None:
        target = Path(index_dir)
        target.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.vectorizer, target / "vectorizer.joblib")
        joblib.dump(self.matrix, target / "tfidf_matrix.joblib")
        (target / "chunks.json").write_text(
            json.dumps([c.to_dict() for c in self.chunks], indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, index_dir: str | Path) -> "TfidfPolicyIndex":
        source = Path(index_dir)
        index = cls(vectorizer=joblib.load(source / "vectorizer.joblib"))
        index.matrix = joblib.load(source / "tfidf_matrix.joblib")
        raw_chunks = json.loads((source / "chunks.json").read_text(encoding="utf-8"))
        index.chunks = [TextChunk(**item) for item in raw_chunks]
        return index
