"""PDF parsing, metadata extraction, and page-aware text chunking."""

import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

from pypdf import PdfReader

from .config import DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_SIZE


@dataclass
class PaperChunk:
    chunk_id: str
    page_num: int
    chunk_index: int
    text: str


@dataclass
class ParsedPaper:
    file_path: Path
    filename: str
    title: str
    num_pages: int
    summary_text: str
    chunks: List[PaperChunk]


def clean_text(raw: str) -> str:
    """Normalize whitespace and strip null/control bytes from extracted PDF text."""
    if not raw:
        return ""
    text = raw.replace("\x00", " ")
    # Join hyphenated line breaks common in two-column papers
    text = re.sub(r"-\s*\n\s*", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _clean_filename_title(pdf_path: Path) -> str:
    stem = re.sub(r"^\d{4}\.\d{4,5}(?:v\d+)?[_\-\s]+", "", pdf_path.stem)
    return re.sub(r"[_\-]+", " ", stem).strip()


def infer_title(reader: PdfReader, first_page_raw: str, pdf_path: Path) -> str:
    """Infer a clean paper title from PDF metadata, first page lines, or filename."""
    try:
        meta_title = (reader.metadata.title or "").strip() if reader.metadata else ""
        if (
            meta_title
            and len(meta_title) >= 6
            and not meta_title.lower().startswith(("untitled", "microsoft word", "arxiv:"))
            and not meta_title.lower().endswith(".pdf")
        ):
            return re.sub(r"\s+", " ", meta_title)[:180]
    except Exception:
        pass

    noise_phrases = (
        "arxiv:",
        "preprint",
        "published as",
        "proceedings of",
        "copyright",
        "provided proper attribution",
        "grants permission",
        "reproduce the tables",
        "journalistic or scholarly",
        "scholarly works",
        "under review",
        "equal contribution",
        "correspondence to",
        "http://",
        "https://",
        "@",
    )

    if first_page_raw:
        lines = [ln.strip() for ln in first_page_raw.splitlines() if ln.strip()]
        candidates = []
        for ln in lines[:18]:
            low = ln.lower()
            if any(skip in low for skip in noise_phrases):
                continue
            # Skip pure numbers / dates / very short fragments
            if len(ln) < 6 or re.fullmatch(r"[\d\W]+", ln):
                continue
            if low.startswith("abstract"):
                break
            candidates.append(ln)
            if len(" ".join(candidates)) >= 35 or len(candidates) >= 2:
                break
        if candidates:
            title_cand = re.sub(r"\s+", " ", " ".join(candidates))[:180]
            if len(title_cand) >= 8:
                return title_cand

    return _clean_filename_title(pdf_path) or pdf_path.stem


def extract_abstract(text: str) -> str:
    """Extract the Abstract section from front-matter text if present."""
    match = re.search(
        r"\babstract\b[:.\s]*(.{120,2200}?)(?=\b1[\s.]+introduction\b|\bintroduction\b|\bkeywords\b|$)",
        text,
        flags=re.IGNORECASE,
    )
    if match:
        return match.group(1).strip()
    return text[:1800].strip()


def split_page_into_chunks(
    text: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> List[str]:
    """Split a page's text into overlapping character chunks aligned to word boundaries."""
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    chunks = []
    start = 0
    step = max(1, chunk_size - chunk_overlap)
    while start < len(text):
        end = min(len(text), start + chunk_size)
        if end < len(text):
            # Try to break at a sentence or word boundary
            boundary = max(text.rfind(". ", start, end), text.rfind(" ", start, end))
            if boundary > start + chunk_size // 2:
                end = boundary + 1
        piece = text[start:end].strip()
        if len(piece) >= 40:
            chunks.append(piece)
        if end >= len(text):
            break
        start += step
    return chunks


def parse_pdf(
    pdf_path: Path,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    max_pages: int = 40,
) -> ParsedPaper:
    """Parse a PDF into page-indexed chunks and a front-matter summary for classification."""
    pdf_path = Path(pdf_path).resolve()
    reader = PdfReader(str(pdf_path))
    num_pages = len(reader.pages)
    pages_to_read = min(num_pages, max_pages)

    first_page_raw = ""
    chunks: List[PaperChunk] = []
    summary_parts: List[str] = []
    global_idx = 0

    for page_idx in range(pages_to_read):
        try:
            raw_page = reader.pages[page_idx].extract_text() or ""
        except Exception:
            raw_page = ""
        if page_idx == 0:
            first_page_raw = raw_page

        cleaned = clean_text(raw_page)
        if not cleaned:
            continue

        if page_idx < 2:
            summary_parts.append(cleaned)

        page_chunks = split_page_into_chunks(cleaned, chunk_size, chunk_overlap)
        for piece in page_chunks:
            chunks.append(
                PaperChunk(
                    chunk_id=f"{pdf_path.name}::p{page_idx + 1}::c{global_idx}",
                    page_num=page_idx + 1,
                    chunk_index=global_idx,
                    text=piece,
                )
            )
            global_idx += 1

    title = infer_title(reader, first_page_raw, pdf_path)
    front_text = " ".join(summary_parts)
    abstract_text = extract_abstract(front_text)
    summary_text = f"Title: {title}. Abstract: {abstract_text}"[:2400]

    # Ensure at least one chunk exists even for image-only/scanned PDFs
    if not chunks:
        chunks.append(
            PaperChunk(
                chunk_id=f"{pdf_path.name}::p1::c0",
                page_num=1,
                chunk_index=0,
                text=f"Title: {title}. Filename: {pdf_path.name}.",
            )
        )

    return ParsedPaper(
        file_path=pdf_path,
        filename=pdf_path.name,
        title=title,
        num_pages=num_pages,
        summary_text=summary_text,
        chunks=chunks,
    )
