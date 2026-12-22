"""End-to-end online RAG pipeline with a fully inspectable trace."""

from __future__ import annotations

import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Any, Callable

from .answer import generate_answer, plan_queries, today_text
from .chunk import chunk_pages
from .fetch import fetch_pages
from .index import BM25Index
from .retrieve import build_context, retrieve
from .web_search import dedupe_key, search_web


@dataclass
class RAGSettings:
    top_results_per_query: int = 8
    fetch_top: int = 5
    chunk_chars: int = 900
    chunk_overlap: int = 150
    top_k: int = 6
    per_source_cap: int = 2
    max_sources: int = 5
    max_context_chars: int = 7000
    search_provider: str = "bing"
    rewrite: bool = True
    fetch_timeout: float = 12.0
    max_page_chars: int = 12000


def _empty_usage() -> dict[str, int]:
    return {"prompt": 0, "completion": 0, "total": 0, "cached": 0}


def _add_usage(total: dict[str, int], usage: dict[str, Any] | None) -> None:
    for key in total:
        total[key] += int((usage or {}).get(key, 0) or 0)


def merge_search_results(query_runs: list[dict[str, Any]], rrf_k: int = 60) -> list[dict[str, Any]]:
    """RRF-fuse the ranked result lists of several planned queries."""
    merged: dict[str, dict[str, Any]] = {}
    for run in query_runs:
        if not run.get("ok"):
            continue
        query = run.get("query", "")
        for row in run.get("results", []):
            url = row.get("url", "")
            key = dedupe_key(url) or url
            if not key:
                continue
            rank = int(row.get("rank") or 0) or 1
            entry = merged.get(key)
            if entry is None:
                entry = {
                    "result": dict(row),
                    "rrf_score": 0.0,
                    "from_queries": [],
                }
                merged[key] = entry
            entry["rrf_score"] += 1.0 / (rrf_k + rank)
            if query and query not in entry["from_queries"]:
                entry["from_queries"].append(query)
            if not entry["result"].get("snippet") and row.get("snippet"):
                entry["result"]["snippet"] = row["snippet"]
    ordered = sorted(merged.values(), key=lambda entry: -entry["rrf_score"])
    rows: list[dict[str, Any]] = []
    for index, entry in enumerate(ordered, start=1):
        row = dict(entry["result"])
        row["rank"] = index
        row["rrf_score"] = round(entry["rrf_score"], 6)
        row["from_queries"] = entry["from_queries"]
        rows.append(row)
    return rows


class WebRAG:
    """Search -> fetch -> chunk -> BM25 -> cite.  All stages are injectable for tests."""

    def __init__(
        self,
        llm: Any | None = None,
        *,
        search_fn: Callable[..., dict[str, Any]] | None = None,
        fetch_fn: Callable[..., list[dict[str, Any]]] | None = None,
    ) -> None:
        self.llm = llm
        self.search_fn = search_fn or search_web
        self.fetch_fn = fetch_fn or fetch_pages

    def run(
        self,
        question: str,
        settings: RAGSettings | None = None,
        *,
        retrieve_only: bool = False,
    ) -> dict[str, Any]:
        settings = settings or RAGSettings()
        question = (question or "").strip()
        started = time.perf_counter()
        today = today_text()
        usage = _empty_usage()
        timeline: list[dict[str, Any]] = []
        result: dict[str, Any] = {
            "ok": False,
            "status": "running",
            "error_type": "",
            "error": "",
            "question": question,
            "answer": "",
            "sources": [],
            "citations": {"cited": [], "invalid_citations": []},
            "quality": {},
            "plan": {},
            "search": {"provider": settings.search_provider, "queries": [], "merged": []},
            "pages": [],
            "chunks": [],
            "retrieval": {"hits": [], "used_hits": [], "index": {}},
            "context": "",
            "usage": usage,
            "timeline": timeline,
            "meta": {
                "model": getattr(self.llm, "model", None),
                "auth_mode": getattr(self.llm, "auth_mode", None),
                "search_provider": settings.search_provider,
                "today": today,
                "retrieved_at": datetime.now().isoformat(timespec="seconds"),
                "settings": asdict(settings),
            },
        }

        def mark(stage: str, stage_started: float, summary: str) -> None:
            timeline.append(
                {
                    "stage": stage,
                    "elapsed_ms": int((time.perf_counter() - stage_started) * 1000),
                    "summary": summary,
                }
            )

        try:
            if not question:
                result.update(ok=False, status="error", error_type="invalid_args", error="问题不能为空")
                return result

            # 1. Query planning -------------------------------------------------
            stage_started = time.perf_counter()
            rewrite = bool(settings.rewrite) and not retrieve_only
            plan = plan_queries(self.llm, question, enabled=rewrite, today=today)
            result["plan"] = plan
            _add_usage(usage, plan.get("usage"))
            mark(
                "plan",
                stage_started,
                f"{'LLM' if plan['planner'] == 'llm' else '回退'}查询规划："
                f"{len(plan['queries'])} 条查询，时效性={plan['time_sensitive']}",
            )
            if plan.get("error"):
                result["plan"]["error"] = plan["error"]

            # 2. Multi-query search --------------------------------------------
            stage_started = time.perf_counter()
            queries: list[str] = list(plan["queries"])
            query_runs: list[dict[str, Any]] = [None] * len(queries)  # type: ignore[list-item]

            def run_search(index: int, query: str) -> None:
                try:
                    response = self.search_fn(
                        query,
                        limit=settings.top_results_per_query,
                        provider=settings.search_provider,
                        timeout=15.0,
                    )
                    if not isinstance(response, dict):
                        raise TypeError("search_fn 必须返回 dict")
                    query_runs[index] = response
                except Exception as exc:
                    query_runs[index] = {
                        "ok": False,
                        "provider": settings.search_provider,
                        "query": query,
                        "results": [],
                        "error_type": "search_error",
                        "error": f"{type(exc).__name__}: {exc}",
                        "elapsed_ms": 0,
                    }

            if len(queries) > 1:
                with ThreadPoolExecutor(max_workers=min(3, len(queries))) as pool:
                    futures = {
                        pool.submit(run_search, index, query): index
                        for index, query in enumerate(queries)
                    }
                    for future in as_completed(futures):
                        future.result()
            else:
                for index, query in enumerate(queries):
                    run_search(index, query)

            search_runs = [run for run in query_runs if isinstance(run, dict)]
            merged = merge_search_results(search_runs)
            result["search"] = {
                "provider": settings.search_provider,
                "queries": search_runs,
                "merged": merged,
                "result_count": len(merged),
                "failed_queries": sum(1 for run in search_runs if not run.get("ok")),
                "total_hits": sum(len(run.get("results", [])) for run in search_runs),
            }
            mark(
                "search",
                stage_started,
                f"{len(search_runs)} 条查询合并为 {len(merged)} 个唯一网页"
                f"（原始命中 {result['search']['total_hits']}）",
            )

            if not merged:
                any_ok = any(run.get("ok") for run in search_runs)
                result.update(
                    ok=bool(any_ok),
                    status="no_evidence" if any_ok else "error",
                    error_type="search_empty" if any_ok else "search_failed",
                    error=(
                        "没有检索到相关网页。"
                        if any_ok
                        else "所有搜索查询都失败了：" + "; ".join(
                            run.get("error", "") for run in search_runs if run.get("error")
                        )
                    ),
                )
                result["usage"] = usage
                result["elapsed_ms"] = int((time.perf_counter() - started) * 1000)
                return result

            # 3. Fetch pages ---------------------------------------------------
            stage_started = time.perf_counter()
            try:
                pages = self.fetch_fn(
                    merged[: settings.fetch_top],
                    limit=settings.fetch_top,
                    timeout=settings.fetch_timeout,
                    max_chars=settings.max_page_chars,
                )
                if not isinstance(pages, list):
                    raise TypeError("fetch_fn 必须返回 list")
            except Exception as exc:
                pages = []
                result["error"] = f"抓取阶段异常：{type(exc).__name__}: {exc}"
            result["pages"] = pages
            usable_pages = sum(1 for page in pages if (page.get("text") or "").strip())
            mark(
                "fetch",
                stage_started,
                f"抓取 {len(pages)} 个页面，其中 {usable_pages} 个有可读文本"
                f"（{sum(1 for page in pages if page.get('from_snippet'))} 个仅使用摘要）",
            )

            # 4. Chunk ---------------------------------------------------------
            stage_started = time.perf_counter()
            chunks = chunk_pages(
                pages,
                max_chars=settings.chunk_chars,
                overlap=settings.chunk_overlap,
            )
            result["chunks"] = chunks
            mark("chunk", stage_started, f"{usable_pages} 个页面切成 {len(chunks)} 个段落块")

            if not chunks:
                result.update(
                    ok=True,
                    status="no_evidence",
                    error_type="no_usable_pages",
                    error="搜索到了网页，但都没有可用的正文或摘要。",
                )
                result["usage"] = usage
                result["elapsed_ms"] = int((time.perf_counter() - started) * 1000)
                return result

            # 5. Retrieve ------------------------------------------------------
            stage_started = time.perf_counter()
            index = BM25Index([chunk.get("text", "") for chunk in chunks])
            hits = retrieve(
                question,
                chunks,
                keywords=plan.get("keywords", []),
                top_k=settings.top_k,
                per_source_cap=settings.per_source_cap,
                index=index,
            )
            result["retrieval"] = {
                "hits": hits,
                "used_hits": [],
                "index": index.stats(),
                "query": " ".join([question, *plan.get("keywords", [])]).strip(),
            }
            mark(
                "retrieve",
                stage_started,
                f"BM25 命中 {len(hits)} 个段落（索引 {index.stats()['documents']} 段，"
                f"词表 {index.stats()['vocabulary']}）",
            )

            if not hits:
                result.update(
                    ok=True,
                    status="no_evidence",
                    error_type="no_relevant_chunks",
                    error="抓取到的页面中没有与问题相关的段落。",
                )
                result["usage"] = usage
                result["elapsed_ms"] = int((time.perf_counter() - started) * 1000)
                return result

            # 6. Build numbered context ---------------------------------------
            stage_started = time.perf_counter()
            packed = build_context(
                hits,
                max_sources=settings.max_sources,
                max_chars=settings.max_context_chars,
                per_source_chunks=settings.per_source_cap,
            )
            result["context"] = packed["context"]
            result["sources"] = packed["sources"]
            result["retrieval"]["used_hits"] = packed["used_hits"]
            mark(
                "context",
                stage_started,
                f"把 {len(packed['used_hits'])} 个段落装入 {len(packed['sources'])} 个编号来源"
                f"（{packed['context_chars']} 字符）",
            )

            if not packed["sources"]:
                result.update(
                    ok=True,
                    status="no_evidence",
                    error_type="empty_context",
                    error="检索到段落但无法组装上下文。",
                )
                result["usage"] = usage
                result["elapsed_ms"] = int((time.perf_counter() - started) * 1000)
                return result

            if retrieve_only:
                result.update(ok=True, status="retrieved", error_type="", error="")
                result["usage"] = usage
                result["elapsed_ms"] = int((time.perf_counter() - started) * 1000)
                return result

            if self.llm is None:
                result.update(
                    ok=False,
                    status="error",
                    error_type="llm_not_configured",
                    error="没有配置模型凭据，无法生成答案（可加 --dsh-account 或 --retrieve-only）。",
                )
                result["usage"] = usage
                result["elapsed_ms"] = int((time.perf_counter() - started) * 1000)
                return result

            # 7. Generate a cited answer --------------------------------------
            stage_started = time.perf_counter()
            try:
                generated = generate_answer(
                    self.llm,
                    question,
                    packed["context"],
                    source_count=len(packed["sources"]),
                    today=today,
                )
            except Exception as exc:
                mark("answer", stage_started, f"生成失败：{type(exc).__name__}")
                result.update(
                    ok=False,
                    status="error",
                    error_type="llm_error",
                    error=f"生成答案失败：{type(exc).__name__}: {exc}",
                )
                result["usage"] = usage
                result["elapsed_ms"] = int((time.perf_counter() - started) * 1000)
                return result

            _add_usage(usage, generated.get("usage"))
            cited = generated["cited"]
            for source in packed["sources"]:
                source["cited"] = source["id"] in cited
            result["answer"] = generated["answer"]
            result["citations"] = {
                "cited": cited,
                "invalid_citations": generated["invalid_citations"],
            }
            result["quality"] = {
                "has_citations": bool(cited),
                "cited_sources": len(cited),
                "used_sources": len(packed["sources"]),
                "invalid_citations": generated["invalid_citations"],
            }
            mark(
                "answer",
                stage_started,
                f"生成答案（{len(generated['answer'])} 字符），引用 {len(cited)} 个来源"
                + (
                    f"，丢弃 {len(generated['invalid_citations'])} 个越界编号"
                    if generated["invalid_citations"]
                    else ""
                ),
            )
            result.update(ok=True, status="answered", error_type="", error="")
            result["usage"] = usage
            result["elapsed_ms"] = int((time.perf_counter() - started) * 1000)
            return result
        except Exception as exc:
            result.update(
                ok=False,
                status="error",
                error_type="pipeline_error",
                error=f"流水线异常：{type(exc).__name__}: {exc}",
                debug={"traceback": traceback.format_exc()},
            )
            result["usage"] = usage
            result["elapsed_ms"] = int((time.perf_counter() - started) * 1000)
            return result
