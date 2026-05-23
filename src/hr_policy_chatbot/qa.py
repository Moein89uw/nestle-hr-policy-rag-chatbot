from __future__ import annotations

import re
from typing import Iterable, List


def _keywords(question: str) -> set[str]:
    words = re.findall(r"[a-zA-Z][a-zA-Z'-]{2,}", question.lower())
    stop = {
        "what", "does", "policy", "about", "tell", "explain", "from", "with", "that",
        "this", "there", "their", "using", "should", "would", "could", "answer", "say",
    }
    return {w for w in words if w not in stop}


def _split_sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]


def answer_from_retrieval(question: str, retrieval_results: list[dict], min_score: float = 0.02) -> str:
    """Create a grounded extractive answer from retrieved chunks.

    The answer is intentionally conservative. It returns sentences from retrieved
    chunks and includes source pages. If similarity is weak, it refuses to answer.
    """
    if not retrieval_results:
        return "I do not know based on the provided policy document."

    best_score = retrieval_results[0].get("score", 0.0)
    if best_score < min_score:
        return "I do not know based on the provided policy document."

    keywords = _keywords(question)
    candidate_sentences: list[tuple[int, str]] = []
    pages: set[int] = set()

    for result in retrieval_results:
        if result.get("score", 0.0) <= 0:
            continue
        page = result.get("page")
        if isinstance(page, int):
            pages.add(page)
        for sentence in _split_sentences(result["text"]):
            sentence_words = set(re.findall(r"[a-zA-Z][a-zA-Z'-]{2,}", sentence.lower()))
            overlap = len(keywords & sentence_words)
            if overlap > 0:
                candidate_sentences.append((overlap, sentence))

    if not candidate_sentences:
        # Fall back to the first two sentences from the strongest chunk.
        candidate_sentences = [(1, s) for s in _split_sentences(retrieval_results[0]["text"])[:2]]

    candidate_sentences.sort(key=lambda x: x[0], reverse=True)
    seen: set[str] = set()
    selected: list[str] = []
    for _, sentence in candidate_sentences:
        normalized = sentence.lower()
        if normalized not in seen:
            selected.append(sentence)
            seen.add(normalized)
        if len(selected) >= 3:
            break

    answer = " ".join(selected).strip()
    if not answer:
        return "I do not know based on the provided policy document."

    source_pages = ", ".join(f"p.{p}" for p in sorted(pages)) if pages else "source chunks"
    return f"{answer}\n\nSources: {source_pages}"
