"""Run the 24-case dev evaluation and write JSON + Markdown reports.

Examples:
    python eval/run_eval.py --demo --mode fc
    python eval/run_eval.py --demo --mode cli
    python eval/run_eval.py --demo --mode mcp
    python eval/run_eval.py --mode fc --dsh-account
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from common.fake_llm import RuleBasedLLM  # noqa: E402
from common.llm_client import LLMClient, LLMConfigError  # noqa: E402
from harness.react import run_agent  # noqa: E402
from judge import evaluate_case, load_cases, summarize, write_markdown  # noqa: E402
from modes.cli.runner import CliProvider  # noqa: E402
from modes.function_call.runner import FunctionCallProvider  # noqa: E402
from modes.mcp.runner import McpProvider  # noqa: E402


def make_provider(mode: str):
    if mode == "fc":
        return FunctionCallProvider()
    if mode == "cli":
        return CliProvider()
    if mode == "mcp":
        return McpProvider()
    raise ValueError(mode)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="week09 24-case dev evaluation")
    parser.add_argument("--mode", choices=["fc", "cli", "mcp"], default="fc")
    parser.add_argument("--demo", action="store_true", help="使用规则化 FakeLLM + mock 数据，不需要 key")
    parser.add_argument("--dsh-account", action="store_true", help="从 ~/.dsh 自动读取 DSH token")
    parser.add_argument("--model", default="deepseek-flash")
    parser.add_argument("--cases", default=str(Path(__file__).with_name("cases_dev.json")))
    parser.add_argument("--limit", type=int, default=0, help="只跑前 N 条，0 表示全部")
    parser.add_argument("--out", default="", help="JSON 输出路径")
    parser.add_argument("--markdown", default="", help="Markdown 输出路径")
    return parser


async def run_all(args: argparse.Namespace) -> int:
    cases = load_cases(args.cases)
    if args.limit:
        cases = cases[: args.limit]
    if not cases:
        print("没有可运行的用例", file=sys.stderr)
        return 2

    if args.demo:
        os.environ["TOOLS_MOCK"] = "1"
        model = "rule-based"
        make_chat: Callable[[], Callable] = lambda: RuleBasedLLM().chat
    else:
        try:
            client = LLMClient.from_env(model=args.model, dsh_account=args.dsh_account)
        except LLMConfigError as exc:
            print(f"配置错误：{exc}", file=sys.stderr)
            return 2
        model = client.model
        make_chat = lambda: client.chat  # noqa: E731

    provider = make_provider(args.mode)
    start = getattr(provider, "start", None)
    close = getattr(provider, "close", None)
    if start is not None:
        await start()

    results: list[dict[str, Any]] = []
    try:
        for index, case in enumerate(cases, start=1):
            trajectory = await run_agent(
                case["question"],
                provider,
                max_steps=int(case.get("max_steps", 5)),
                chat_fn=make_chat(),
                mode=args.mode,
            )
            result = evaluate_case(case, trajectory)
            results.append(result)
            status = "PASS" if result["passed"] else "FAIL"
            print(f"[{index:02d}/{len(cases)}] {result['id']} {status} steps={result['steps']} tools={result['tools']}")
            if not result["passed"]:
                print(f"       原因：{'；'.join(result['reasons'])}")
    finally:
        if close is not None:
            await close()

    summary = summarize(results)
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    payload = {
        "mode": args.mode,
        "demo": bool(args.demo),
        "model": model,
        "cases_file": str(Path(args.cases).resolve()),
        "generated_at": stamp,
        "summary": summary,
        "cases": results,
    }
    out_path = Path(args.out) if args.out else Path(__file__).with_name(f"results_{args.mode}.json")
    md_path = Path(args.markdown) if args.markdown else Path(__file__).with_name(f"results_{args.mode}.md")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_markdown(results, summary, md_path)

    print()
    print(
        f"通过 {summary['passed']}/{summary['total']}（{summary['overall_score']}%） · "
        f"基础 {summary['basic_score']}% · 可靠 {summary['reliability_score']}% · "
        f"溯源 {summary['traceability_score']}% · 平均 {summary['avg_steps']} 步"
    )
    print(f"JSON: {out_path}")
    print(f"MD:   {md_path}")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return asyncio.run(run_all(args))
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
