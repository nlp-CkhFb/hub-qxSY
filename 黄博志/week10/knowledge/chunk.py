"""Split fetched pages into overlapping, source-tagged chunks."""

from __future__ import annotations

import re
from typing import Any

_SENTENCE_SPLIT = re.compile(r"(?<=[。！？!?；;])|\n+")


def _clean(text: str) -> str:
    return re.sub(r"[ \t\u00a0\u3000]+", " ", text).strip()


def _sentences(text: str) -> list[str]:
    return [piece.strip() for piece in _SENTENCE_SPLIT.split(text) if piece.strip()]


def _hard_split(text: str, limit: int) -> list[str]:
    return [text[index : index + limit] for index in range(0, len(text), limit)]


def _overlap_tail(text: str, overlap: int) -> str:
    if overlap <= 0 or not text:
        return ""
    tail = text[-overlap:]
    for separator in ("\n", "。", "！", "？", "；", "!", "?", ";"):
        index = tail.find(separator)
        if 0 <= index < len(tail) - 1:
            candidate = tail[index + 1 :].strip()
            if candidate:
                return candidate
    return tail.strip()


def chunk_text(text: str, max_chars: int = 900, overlap: int = 150) -> list[str]:
    """Pack paragraphs/sentences into chunks, carrying a small overlap."""
    max_chars = max(200, int(max_chars))
    overlap = max(0, min(int(overlap), max_chars // 3))
    paragraphs = [_clean(line) for line in (text or "").splitlines()]
    paragraphs = [paragraph for paragraph in paragraphs if paragraph]

    chunks: list[str] = []
    current = ""

    def add_unit(unit: str) -> None:
        nonlocal current
        unit = unit.strip()
        if not unit:
            return
        if not current:
            current = unit
            return
        if len(current) + 1 + len(unit) <= max_chars:
            current += "\n" + unit
            return
        previous = current
        chunks.append(previous)
        tail = _overlap_tail(previous, overlap)
        if tail and len(tail) + 1 + len(unit) <= max_chars:
            current = tail + "\n" + unit
        else:
            current = unit

    for paragraph in paragraphs:
        if len(paragraph) <= max_chars:
            add_unit(paragraph)
            continue
        for sentence in _sentences(paragraph):
            for piece in _hard_split(sentence, max_chars) if len(sentence) > max_chars else [sentence]:
                add_unit(piece)
    if current.strip():
        chunks.append(current.strip())
    return chunks


def chunk_pages(
    pages: list[dict[str, Any]],
    *,
    max_chars: int = 900,
    overlap: int = 150,
) -> list[dict[str, Any]]:
    """Return chunk dicts carrying enough metadata to cite the original page."""
    chunks: list[dict[str, Any]] = []
    for page_index, page in enumerate(pages, start=1):
        text = (page.get("text") or "").strip()
        if not text:
            continue
        pieces = chunk_text(text, max_chars=max_chars, overlap=overlap)
        for chunk_index, piece in enumerate(pieces, start=1):
            chunks.append(
                {
                    "chunk_id": f"p{page_index:02d}c{chunk_index:02d}",
                    "page_index": page_index,
                    "chunk_index": chunk_index,
                    "text": piece,
                    "chars": len(piece),
                    "url": page.get("url") or page.get("final_url") or "",
                    "final_url": page.get("final_url") or page.get("url") or "",
                    "title": page.get("title") or "未命名网页",
                    "site": page.get("site") or "",
                    "published": page.get("published") or "",
                    "from_snippet": bool(page.get("from_snippet")),
                    "source": page.get("source") or "",
                }
            )
    return chunks
