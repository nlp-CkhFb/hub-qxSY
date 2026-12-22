"""BM25 retrieval with title boost, per-source diversity, and context packing."""

from __future__ import annotations

from typing import Any

from .index import BM25Index, tokenize
from .web_search import dedupe_key


def _jaccard(left: set[str], right: set[str]) -> float:
    if not left or not right:
        return 0.0
    return len(left & right) / len(left | right)


def retrieve(
    question: str,
    chunks: list[dict[str, Any]],
    *,
    keywords: list[str] | None = None,
    top_k: int = 6,
    per_source_cap: int = 2,
    index: BM25Index | None = None,
    minimum_score: float = 0.0,
) -> list[dict[str, Any]]:
    """Rank chunks against the question and select a diverse top-k list."""
    if not chunks:
        return []
    query = " ".join([question or "", *[str(word) for word in (keywords or [])]]).strip()
    if not query:
        return []
    if index is None:
        index = BM25Index([chunk.get("text", "") for chunk in chunks])
    scored = index.search(query)
    if not scored:
        return []

    query_tokens = set(tokenize(query))
    candidates: list[dict[str, Any]] = []
    for chunk_index, base_score in scored:
        chunk = chunks[chunk_index]
        title_tokens = set(tokenize(chunk.get("title", "")))
        overlap = len(query_tokens & title_tokens)
        title_ratio = overlap / max(1, len(query_tokens))
        # A mild title boost: BM25 already scores the body; the title is extra signal.
        score = base_score * (1.0 + 0.15 * title_ratio)
        candidates.append(
            {
                **chunk,
                "bm25_score": round(base_score, 4),
                "title_overlap": overlap,
                "score": round(score, 4),
            }
        )
    candidates.sort(key=lambda row: (-row["score"], row.get("chunk_id", "")))

    selected: list[dict[str, Any]] = []
    source_counts: dict[str, int] = {}
    selected_token_sets: list[set[str]] = []
    for candidate in candidates:
        if candidate["score"] <= minimum_score:
            continue
        key = dedupe_key(candidate.get("url", "")) or candidate.get("url", "")
        if source_counts.get(key, 0) >= per_source_cap:
            continue
        tokens = set(tokenize(candidate.get("text", "")))
        if any(_jaccard(tokens, other) > 0.85 for other in selected_token_sets):
            continue
        source_counts[key] = source_counts.get(key, 0) + 1
        selected_token_sets.append(tokens)
        selected.append(
            {
                "rank": len(selected) + 1,
                "score": candidate["score"],
                "bm25_score": candidate["bm25_score"],
                "title_overlap": candidate["title_overlap"],
                "chunk_id": candidate.get("chunk_id", ""),
                "page_index": candidate.get("page_index", 0),
                "chunk_index": candidate.get("chunk_index", 0),
                "text": candidate.get("text", ""),
                "chars": candidate.get("chars", 0),
                "url": candidate.get("url", ""),
                "title": candidate.get("title", ""),
                "site": candidate.get("site", ""),
                "published": candidate.get("published", ""),
                "from_snippet": bool(candidate.get("from_snippet")),
                "source": candidate.get("source", ""),
            }
        )
        if len(selected) >= max(1, top_k):
            break
    return selected


def build_context(
    hits: list[dict[str, Any]],
    *,
    max_sources: int = 5,
    max_chars: int = 7000,
    per_source_chunks: int = 2,
) -> dict[str, Any]:
    """Group hits by URL and build numbered ``[n]`` context blocks."""
    groups: list[dict[str, Any]] = []
    by_key: dict[str, dict[str, Any]] = {}
    for hit in hits:
        key = dedupe_key(hit.get("url", "")) or hit.get("url", "")
        group = by_key.get(key)
        if group is None:
            if len(groups) >= max_sources:
                continue
            group = {"key": key, "hits": []}
            by_key[key] = group
            groups.append(group)
        if len(group["hits"]) < per_source_chunks:
            group["hits"].append(hit)

    blocks: list[str] = []
    sources: list[dict[str, Any]] = []
    used_hits: list[dict[str, Any]] = []
    total_chars = 0
    for group in groups:
        hits_in_group = group["hits"]
        if not hits_in_group:
            continue
        first = hits_in_group[0]
        source_id = len(sources) + 1
        snippet_note = "（仅搜索摘要，未抓取到正文）" if first.get("from_snippet") else ""
        header = (
            f"[{source_id}] 标题：{first.get('title') or '未命名网页'}{snippet_note}\n"
            f"URL：{first.get('url', '')}\n"
            f"站点：{first.get('site') or '未知'}\n"
            f"发布时间：{first.get('published') or '未知'}\n"
            "摘录：\n"
        )
        remaining = max_chars - total_chars - len(header)
        if remaining < 120:
            break
        parts: list[str] = []
        selected_hits: list[dict[str, Any]] = []
        for hit in hits_in_group:
            text = (hit.get("text") or "").strip()
            if not text:
                continue
            budget = remaining - (1 if parts else 0)
            if len(text) > budget:
                if budget < 200 and (parts or blocks):
                    break
                text = text[: max(0, budget)].rstrip()
            if not text:
                break
            parts.append(text)
            selected_hits.append(hit)
            remaining -= len(text) + 1
        if not parts:
            if blocks:
                break
            continue
        block = header + "\n".join(parts)
        blocks.append(block)
        total_chars += len(block) + 2
        used_hits.extend(selected_hits)
        sources.append(
            {
                "id": source_id,
                "title": first.get("title") or "未命名网页",
                "url": first.get("url", ""),
                "site": first.get("site", ""),
                "published": first.get("published", ""),
                "from_snippet": bool(first.get("from_snippet")),
                "chunk_ids": [hit.get("chunk_id", "") for hit in selected_hits],
                "cited": False,
            }
        )
    return {
        "context": "\n\n".join(blocks),
        "sources": sources,
        "used_hits": used_hits,
        "context_chars": len("\n\n".join(blocks)),
    }
