from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Iterable, List

from .document_loader import PageText


@dataclass(frozen=True)
class TextChunk:
    """A retrievable text chunk with simple page/source metadata."""

    chunk_id: str
    text: str
    page: int
    source: str

    def to_dict(self) -> dict:
        return asdict(self)


def _sliding_windows(words: list[str], chunk_size_words: int, overlap_words: int) -> Iterable[list[str]]:
    if chunk_size_words <= 0:
        raise ValueError("chunk_size_words must be positive")
    if overlap_words >= chunk_size_words:
        raise ValueError("overlap_words must be smaller than chunk_size_words")

    step = chunk_size_words - overlap_words
    for start in range(0, len(words), step):
        window = words[start : start + chunk_size_words]
        if window:
            yield window
        if start + chunk_size_words >= len(words):
            break


def chunk_pages(
    pages: list[PageText],
    chunk_size_words: int = 180,
    overlap_words: int = 40,
) -> list[TextChunk]:
    """Split page-level text into overlapping word chunks."""
    chunks: list[TextChunk] = []
    for page in pages:
        words = page.text.split()
        if not words:
            continue
        for window_index, window in enumerate(_sliding_windows(words, chunk_size_words, overlap_words), start=1):
            chunk_text = " ".join(window).strip()
            if chunk_text:
                chunks.append(
                    TextChunk(
                        chunk_id=f"{page.source}-p{page.page}-c{window_index}",
                        text=chunk_text,
                        page=page.page,
                        source=page.source,
                    )
                )
    return chunks
