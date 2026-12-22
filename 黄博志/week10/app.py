#!/usr/bin/env python3
"""Command-line entry point for the online RAG pipeline.

Examples
--------
    python app.py "DeepSeek 最新模型是什么？" --dsh-account
    python app.py "本周 AI 行业有哪些重要发布？" --provider auto --json outputs/run.json
    python app.py "DeepSeek V4" --retrieve-only
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from common.llm_client import LLMClient, LLMConfigError
from knowledge.pipeline import RAGSettings, WebRAG
from knowledge.web_search import provider_names


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="联网 RAG：搜索网页 -> 抓取正文 -> 分块 -> BM25 检索 -> 带引用回答",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "凭据读取顺序：LLM_API_KEY / DEEPSEEK_API_KEY / OPENAI_API_KEY -> "
            "DSH_AUTH_TOKEN -> --dsh-account 读取 ~/.dsh/.credentials.yaml。\n"
            "示例：python app.py \"DeepSeek 最新模型是什么？\" --dsh-account"
        ),
    )
    parser.add_argument("question", help="要回答的问题")
    parser.add_argument(
        "--retrieve-only",
        action="store_true",
        help="只检索并输出编号证据，不调用模型生成答案",
    )
    parser.add_argument(
        "--provider",
        choices=provider_names(),
        default="bing",
        help="网页搜索提供方（默认 bing；auto 在 Bing 无结果时切东方财富）",
    )
    parser.add_argument("--fetch-top", type=int, default=5, help="抓取搜索结果的前 N 个网页")
    parser.add_argument("--top-k", type=int, default=6, help="BM25 检索返回的段落数")
    parser.add_argument("--max-sources", type=int, default=5, help="答案最多使用的来源数")
    parser.add_argument("--per-source-cap", type=int, default=2, help="同一网页最多取几个段落")
    parser.add_argument("--chunk-chars", type=int, default=900, help="每个段落块的目标字符数")
    parser.add_argument("--chunk-overlap", type=int, default=150, help="相邻段落块的重叠字符数")
    parser.add_argument("--max-context-chars", type=int, default=7000, help="送入模型的证据字符预算")
    parser.add_argument("--no-rewrite", action="store_true", help="禁用模型查询规划，只搜原问题")
    parser.add_argument("--model", help="覆盖模型名（默认 deepseek-flash）")
    parser.add_argument("--base-url", help="覆盖 OpenAI 兼容 API 地址")
    parser.add_argument(
        "--dsh-account",
        dest="dsh_account",
        action="store_true",
        default=True,
        help="没有普通 API key 时读取 DSH 账号凭据（默认开启）",
    )
    parser.add_argument(
        "--no-dsh-account",
        dest="dsh_account",
        action="store_false",
        help="不要自动读取 DSH 凭据",
    )
    parser.add_argument("--json", dest="json_path", help="把完整结果写入 JSON 文件")
    parser.add_argument("--quiet", action="store_true", help="只打印答案与来源，不打印阶段摘要")
    return parser


def print_result(result: dict[str, Any], *, quiet: bool = False) -> None:
    status = result.get("status", "unknown")
    print(f"\n问题：{result.get('question', '')}")
    print(f"状态：{status}  ok={str(bool(result.get('ok'))).lower()}")
    if result.get("error"):
        print(f"说明：{result['error']}")

    if result.get("answer"):
        print("\n答案")
        print("-" * 72)
        print(result["answer"])

    sources = result.get("sources") or []
    if sources:
        print("\n来源")
        print("-" * 72)
        for source in sources:
            marker = "已引用" if source.get("cited") else "未引用"
            extra = "（仅搜索摘要）" if source.get("from_snippet") else ""
            date = f"  {source['published']}" if source.get("published") else ""
            print(f"[{source['id']}] {source.get('title', '未命名网页')}  [{marker}]{extra}{date}")
            print(f"    {source.get('url', '')}")
            site = source.get("site")
            if site:
                print(f"    站点：{site}")

    context = result.get("context") or ""
    if context and not result.get("answer"):
        print("\n编号证据")
        print("-" * 72)
        print(context)

    if not quiet:
        usage = result.get("usage") or {}
        print("\n运行摘要")
        print("-" * 72)
        print(
            f"耗时 {result.get('elapsed_ms', 0)} ms；Token "
            f"prompt={usage.get('prompt', 0)} completion={usage.get('completion', 0)} "
            f"total={usage.get('total', 0)} cached={usage.get('cached', 0)}"
        )
        meta = result.get("meta") or {}
        if meta:
            print(
                f"模型：{meta.get('model') or '-'}（{meta.get('auth_mode') or '-'}）；"
                f"搜索：{meta.get('search_provider') or '-'}；日期：{meta.get('today') or '-'}"
            )
        plan = result.get("plan") or {}
        if plan:
            print(f"查询规划（{plan.get('planner')}）：{plan.get('queries', [])}")
        search = result.get("search") or {}
        print(
            f"搜索合并：{search.get('result_count', 0)} 个唯一网页，"
            f"失败查询 {search.get('failed_queries', 0)} 条，"
            f"默认 Provider：{search.get('provider', '-')}"
        )
        for stage in result.get("timeline", []):
            print(f"  - {stage.get('stage'):<8} {stage.get('elapsed_ms', 0):>6} ms  {stage.get('summary', '')}")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    question = args.question.strip()
    if not question:
        print("错误：问题不能为空。", file=sys.stderr)
        return 2

    llm = None
    llm_error = ""
    if not args.retrieve_only:
        try:
            llm = LLMClient.from_env(
                model=args.model,
                base_url=args.base_url,
                dsh_account=args.dsh_account,
            )
        except LLMConfigError as exc:
            llm_error = str(exc)

    settings = RAGSettings(
        top_results_per_query=8,
        fetch_top=max(1, args.fetch_top),
        chunk_chars=max(200, args.chunk_chars),
        chunk_overlap=max(0, args.chunk_overlap),
        top_k=max(1, args.top_k),
        per_source_cap=max(1, args.per_source_cap),
        max_sources=max(1, args.max_sources),
        max_context_chars=max(500, args.max_context_chars),
        search_provider=args.provider,
        rewrite=not args.no_rewrite,
    )
    rag = WebRAG(llm)

    if not args.retrieve_only and llm is None:
        # Let the pipeline produce the standard "llm_not_configured" result
        # after doing the retrieval work, so retrieval-only output stays useful.
        print(f"提示：{llm_error}", file=sys.stderr)

    try:
        result = rag.run(question, settings, retrieve_only=args.retrieve_only)
    except Exception as exc:  # WebRAG already catches most failures; this is last-resort CLI UX.
        print(f"运行失败：{type(exc).__name__}: {exc}", file=sys.stderr)
        return 2

    result["meta"]["cli"] = {
        "retrieve_only": args.retrieve_only,
        "provider": args.provider,
        "model_override": args.model,
    }
    print_result(result, quiet=args.quiet)

    if args.json_path:
        path = Path(args.json_path).expanduser()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n完整结果已写入：{path}")

    return 0 if result.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
