"""Ingest PDF and Markdown documents into token-bounded chunks.

Usage:
    python src/ingest.py
    python src/ingest.py --data-dir data --output data/chunks.json
    python src/ingest.py --chunk-size 500 --overlap 50

Each chunk record has the fields: chunk_id, source, page, text.
"""
from __future__ import annotations

import argparse
import bisect
import json
import re
import sys
from pathlib import Path
from typing import List, Tuple

from pypdf import PdfReader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "chunks.json"

CHUNK_SIZE = 500      # target tokens per chunk
CHUNK_OVERLAP = 50    # tokens shared by two neighbouring chunks

# A token is a word (letters/digits) or a single punctuation mark.
TOKEN_RE = re.compile(r"\w+|[^\w\s]")


def tokenize(text: str) -> List[str]:
    """Split text into word and punctuation tokens."""
    return TOKEN_RE.findall(text)


def clean_text(text: str) -> str:
    """Normalize whitespace and repair common PDF line-break artifacts."""
    text = (text or "").replace("\u00ad", "")           # soft hyphen
    text = text.replace("\x00", " ")
    text = re.sub(r"(\w)-\s*\n\s*(\w)", r"\1\2", text)  # "exam-\nple" -> "example"
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def read_pdf_pages(path: Path) -> List[Tuple[int, str]]:
    """Return a list of (page_number, text). Page numbers start at 1."""
    reader = PdfReader(str(path))
    if reader.is_encrypted:
        try:
            reader.decrypt("")
        except Exception as exc:  # pragma: no cover - depends on file
            raise ValueError(f"encrypted PDF: {path.name}") from exc
    pages: List[Tuple[int, str]] = []
    for number, page in enumerate(reader.pages, start=1):
        try:
            text = page.extract_text() or ""
        except Exception:
            text = ""
        pages.append((number, clean_text(text)))
    return pages


def read_markdown_pages(path: Path) -> List[Tuple[int, str]]:
    """Markdown has no pages, so all text is page 1."""
    return [(1, clean_text(path.read_text(encoding="utf-8", errors="replace")))]


def chunk_document(
    pages: List[Tuple[int, str]],
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> List[Tuple[int, str]]:
    """Split pages into ~chunk_size token windows with `overlap` shared tokens.

    Windows are cut from the original text, so the text of a chunk keeps its
    punctuation, headings and table layout. Chunks may cross page boundaries;
    the reported page is the page where the chunk starts.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and < chunk_size")

    # Join all pages into one string and remember where each page begins.
    page_starts: List[int] = []
    page_numbers: List[int] = []
    parts: List[str] = []
    offset = 0
    for page_number, text in pages:
        if not text:
            continue
        page_starts.append(offset)
        page_numbers.append(page_number)
        parts.append(text)
        offset += len(text) + 1  # +1 for the "\n" separator
    full_text = "\n".join(parts)

    # Token spans (start, end) in full_text.
    spans = [(m.start(), m.end()) for m in TOKEN_RE.finditer(full_text)]
    if not spans:
        return []

    step = chunk_size - overlap
    chunks: List[Tuple[int, str]] = []
    start = 0
    total = len(spans)
    while start < total:
        end = min(start + chunk_size, total)
        char_start = spans[start][0]
        char_end = spans[end - 1][1]
        page = page_numbers[bisect.bisect_right(page_starts, char_start) - 1]
        chunks.append((page, full_text[char_start:char_end]))
        if end >= total:
            break
        start += step
    return chunks


def list_documents(data_dir: Path) -> List[Path]:
    """Find all .pdf and .md files, sorted by path."""
    docs = [
        p for p in data_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in {".pdf", ".md"}
    ]
    return sorted(docs)


def ingest(data_dir: Path, chunk_size: int, overlap: int) -> Tuple[List[dict], List[dict]]:
    """Ingest every document in data_dir. Return (chunks, errors)."""
    chunks: List[dict] = []
    errors: List[dict] = []

    for path in list_documents(data_dir):
        source = path.relative_to(data_dir).as_posix()
        stem = re.sub(r"[^A-Za-z0-9]+", "_", path.stem).strip("_").lower()
        try:
            if path.suffix.lower() == ".pdf":
                pages = read_pdf_pages(path)
            else:
                pages = read_markdown_pages(path)
            doc_chunks = chunk_document(pages, chunk_size, overlap)
        except Exception as exc:
            errors.append({"source": source, "error": f"{type(exc).__name__}: {exc}"})
            continue

        for index, (page, text) in enumerate(doc_chunks, start=1):
            chunks.append({
                "chunk_id": f"{stem}_p{page:03d}_{index:04d}",
                "source": source,
                "page": page,
                "text": text,
            })
    return chunks, errors


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Chunk PDF/Markdown docs into chunks.json")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--chunk-size", type=int, default=CHUNK_SIZE)
    parser.add_argument("--overlap", type=int, default=CHUNK_OVERLAP)
    args = parser.parse_args(argv)

    data_dir: Path = args.data_dir
    if not data_dir.is_dir():
        print(f"Data directory not found: {data_dir}", file=sys.stderr)
        return 1

    chunks, errors = ingest(data_dir, args.chunk_size, args.overlap)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as fh:
        json.dump(chunks, fh, ensure_ascii=False, indent=1)

    per_source: dict = {}
    for c in chunks:
        per_source[c["source"]] = per_source.get(c["source"], 0) + 1
    for source, count in sorted(per_source.items()):
        print(f"  {source}: {count} chunks")
    for err in errors:
        print(f"  SKIP {err['source']}: {err['error']}", file=sys.stderr)

    avg_tokens = sum(len(tokenize(c["text"])) for c in chunks) / len(chunks) if chunks else 0.0
    print(
        f"Wrote {len(chunks)} chunks from {len(per_source)} documents to {args.output} "
        f"(avg {avg_tokens:.1f} tokens/chunk)"
    )
    return 0 if chunks else 1


if __name__ == "__main__":
    raise SystemExit(main())
