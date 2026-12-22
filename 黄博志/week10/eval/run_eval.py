#!/usr/bin/env python3
"""Batch evaluation for the online RAG.

    python eval/run_eval.py --limit 5 --dsh-account
    python eval/run_eval.py --input eval/questions.jsonl --limit 0 --provider auto

The report is JSON (full rows) plus CSV (for spreadsheets).  This is an
inspectable quality checklist, not an automatic correctness oracle: without a
human/LLM judge it can measure citation rate, invalid citations, evidence
availability, latency, and status distribution, but not factual accuracy.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import Counter
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.llm_client import LLMClient, LLMConfigError
from knowledge.pipeline import RAGSettings, WebRAG
from knowledge.web_search import provider_names


def read_questions(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise SystemExit(f"{path}:{line_number} 不是合法 JSON：{exc}") from exc
            question = (row.get("question") or "").strip()
            if not question:
                raise SystemExit(f"{path}:{line_number} 缺少 question")
            row["question"] = question
            row.setdefault("id", f"q{len(rows) + 1:02d}")
            rows.append(row)
    return rows


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="批量运行联网 RAG 并生成评估报告")
    parser.add_argument("--input", default=str(ROOT / "eval" / "questions.jsonl"))
    parser.add_argument("--limit", type=int, default=5, help="只跑前 N 题；0 表示全部")
    parser.add_argument("--provider", choices=provider_names(), default="bing")
    parser.add_argument("--retrieve-only", action="store_true")
    parser.add_argument("--fetch-top", type=int, default=5)
    parser.add_argument("--top-k", type=int, default=6)
    parser.add_argument("--max-sources", type=int, default=5)
    parser.add_argument("--model")
    parser.add_argument("--base-url")
    parser.add_argument(
        "--dsh-account",
        dest="dsh_account",
        action="store_true",
        default=True,
        help="没有普通 API key 时使用 DSH 账号凭据（默认开启）",
    )
    parser.add_argument("--no-dsh-account", dest="dsh_account", action="store_false")
    parser.add_argument("--output", help="JSON 报告路径（默认 outputs/eval_<时间>.json）")
    parser.add_argument("--csv", help="CSV 报告路径（默认与 JSON 同名 .csv）")
    return parser


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    statuses = Counter(row["status"] for row in rows)
    answered = [row for row in rows if row["status"] == "answered"]
    total = len(rows)
    return {
        "total": total,
        "status_counts": dict(statuses),
        "ok_rate": round(sum(1 for row in rows if row["ok"]) / total, 4) if total else 0,
        "answer_rate": round(len(answered) / total, 4) if total else 0,
        "citation_rate": round(
            sum(1 for row in answered if row["cited_sources"] > 0) / len(answered), 4
        )
        if answered
        else 0,
        "invalid_citation_answers": sum(1 for row in rows if row["invalid_citations"]),
        "avg_elapsed_ms": round(
            sum(row["elapsed_ms"] for row in rows) / total, 1
        )
        if total
        else 0,
        "avg_sources": round(sum(row["sources"] for row in rows) / total, 2) if total else 0,
        "avg_cited_sources": round(sum(row["cited_sources"] for row in rows) / total, 2)
        if total
        else 0,
        "avg_tokens": round(sum(row["usage_total"] for row in rows) / total, 1) if total else 0,
    }


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    input_path = Path(args.input)
    questions = read_questions(input_path)
    if args.limit > 0:
        questions = questions[: args.limit]
    if not questions:
        print("输入中没有问题。", file=sys.stderr)
        return 2

    llm = None
    if not args.retrieve_only:
        try:
            llm = LLMClient.from_env(
                model=args.model,
                base_url=args.base_url,
                dsh_account=args.dsh_account,
            )
        except LLMConfigError as exc:
            print(f"无法初始化模型：{exc}", file=sys.stderr)
            return 2

    settings = RAGSettings(
        fetch_top=args.fetch_top,
        top_k=args.top_k,
        max_sources=args.max_sources,
        search_provider=args.provider,
    )
    rag = WebRAG(llm)
    started = time.perf_counter()
    rows: list[dict[str, Any]] = []
    for index, item in enumerate(questions, start=1):
        question = item["question"]
        print(f"[{index}/{len(questions)}] {question}", flush=True)
        result = rag.run(question, settings, retrieve_only=args.retrieve_only)
        sources = result.get("sources") or []
        citations = result.get("citations") or {}
        row = {
            "id": item.get("id", f"q{index:02d}"),
            "category": item.get("category", ""),
            "question": question,
            "status": result.get("status", ""),
            "ok": bool(result.get("ok")),
            "error_type": result.get("error_type", ""),
            "error": result.get("error", ""),
            "elapsed_ms": int(result.get("elapsed_ms", 0)),
            "answer": result.get("answer", ""),
            "sources": len(sources),
            "cited_sources": len(citations.get("cited") or []),
            "invalid_citations": list(citations.get("invalid_citations") or []),
            "usage_total": int((result.get("usage") or {}).get("total", 0)),
            "planner": (result.get("plan") or {}).get("planner", ""),
            "queries": (result.get("plan") or {}).get("queries", []),
            "search_results": int((result.get("search") or {}).get("result_count", 0)),
            "source_titles": [source.get("title") for source in sources],
            "source_urls": [source.get("url") for source in sources],
            "quality": result.get("quality", {}),
            "context_chars": len(result.get("context", "")),
        }
        rows.append(row)
        print(
            f"    -> {row['status']} | {row['elapsed_ms']} ms | "
            f"来源 {row['sources']} / 引用 {row['cited_sources']} | "
            f"token {row['usage_total']}"
        )

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = (
        Path(args.output).expanduser()
        if args.output
        else ROOT / "outputs" / f"eval_{timestamp}.json"
    )
    csv_path = (
        Path(args.csv).expanduser()
        if args.csv
        else output_path.with_suffix(".csv")
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    report = {
        "run_at": datetime.now().isoformat(timespec="seconds"),
        "input": str(input_path),
        "settings": asdict(settings),
        "retrieve_only": args.retrieve_only,
        "model": getattr(llm, "model", None),
        "duration_ms": int((time.perf_counter() - started) * 1000),
        "summary": summarize(rows),
        "rows": rows,
    }
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    fieldnames = [
        "id",
        "category",
        "question",
        "status",
        "ok",
        "error_type",
        "error",
        "elapsed_ms",
        "sources",
        "cited_sources",
        "invalid_citations",
        "usage_total",
        "planner",
        "queries",
        "search_results",
        "answer",
        "source_titles",
        "source_urls",
        "context_chars",
    ]
    with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    **row,
                    "ok": "yes" if row["ok"] else "no",
                    "invalid_citations": ",".join(str(item) for item in row["invalid_citations"]),
                    "queries": " || ".join(row["queries"]),
                    "source_titles": " || ".join(title or "" for title in row["source_titles"]),
                    "source_urls": " || ".join(url or "" for url in row["source_urls"]),
                }
            )

    print("\n汇总")
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
    print(f"\nJSON：{output_path}")
    print(f"CSV：{csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
