from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Iterable, List


@dataclass(frozen=True)
class PageText:
    """Text extracted from one source page or text section."""

    page: int
    text: str
    source: str


def _normalize_text(text: str) -> str:
    text = text.replace("\u00a0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def load_pdf(path: str | Path) -> List[PageText]:
    """Load a PDF into page-level text records using pypdf."""
    from pypdf import PdfReader

    pdf_path = Path(path)
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    reader = PdfReader(str(pdf_path))
    pages: list[PageText] = []
    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        cleaned = _normalize_text(text)
        if cleaned:
            pages.append(PageText(page=page_number, text=cleaned, source=pdf_path.name))
    if not pages:
        raise ValueError(f"No extractable text found in {pdf_path}")
    return pages


def load_text(path: str | Path) -> List[PageText]:
    """Load a plain-text policy file as pseudo-pages split by blank lines."""
    txt_path = Path(path)
    if not txt_path.exists():
        raise FileNotFoundError(f"Text file not found: {txt_path}")

    text = _normalize_text(txt_path.read_text(encoding="utf-8"))
    sections = [s.strip() for s in re.split(r"\n\s*\n", text) if s.strip()]
    return [PageText(page=i, text=section, source=txt_path.name) for i, section in enumerate(sections, start=1)]


def load_document(path: str | Path) -> List[PageText]:
    """Load a PDF or TXT source document."""
    source = Path(path)
    suffix = source.suffix.lower()
    if suffix == ".pdf":
        return load_pdf(source)
    if suffix in {".txt", ".md"}:
        return load_text(source)
    raise ValueError(f"Unsupported document type: {source.suffix}. Use PDF or TXT.")
