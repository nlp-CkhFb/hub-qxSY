"""week09 entry point: one harness, three transports.

Examples:
    python main.py "计算 (12+8)*3" --demo
    python main.py "茅台现在多少钱" --mode cli --dsh-account
    python main.py "北京天气" --mode mcp --dsh-account
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _configure_console() -> None:
    """Use UTF-8 for pipes/redirection; keep a real terminal's encoding.

    A Chinese Windows console is often GBK.  When stdout is a pipe (the DSH
    harness, tests, `> out.txt`), the reader normally expects UTF-8, so we
    switch that stream to UTF-8.  A real TTY keeps its own encoding, which is
    what that terminal can actually display.  Either way, unencodable
    characters are replaced instead of raising UnicodeEncodeError.
    """
    for stream in (sys.stdout, sys.stderr):
        if stream is None or not hasattr(stream, "reconfigure"):
            continue
        try:
            is_tty = bool(getattr(stream, "isatty", lambda: False)())
            if is_tty:
                stream.reconfigure(errors="replace")
            else:
                stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


_configure_console()

from common.fake_llm import RuleBasedLLM  # noqa: E402
from common.llm_client import LLMClient, LLMConfigError  # noqa: E402
from common.trajectory import Trajectory  # noqa: E402
from harness.react import ChatFn, run_agent  # noqa: E402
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
    raise ValueError(f"unknown mode: {mode}")


def render(trajectory: Trajectory, *, as_json: bool = False) -> None:
    if as_json:
        print(json.dumps(trajectory.to_dict(), ensure_ascii=False, indent=2))
        return
    print(
        f"[{trajectory.mode}] {len(trajectory.steps)} 步 · {trajectory.total_ms} ms · "
        f"finish={trajectory.finish_reason} · tokens={trajectory.total_tokens.get('total', 0)}"
    )
    for step in trajectory.steps:
        status = "ok" if step.ok else (step.error_type or "failed")
        args = json.dumps(step.args, ensure_ascii=False)
        print(f"  {step.step}. {step.tool}({args}) -> {status} ({step.latency_ms} ms)")
    print()
    print(trajectory.final_answer)


async def run_one(provider: Any, question: str, chat_fn: ChatFn, max_steps: int, mode: str) -> Trajectory:
    return await run_agent(
        question,
        provider,
        max_steps=max_steps,
        emit=None,
        chat_fn=chat_fn,
        mode=mode,
    )


async def main_async(args: argparse.Namespace) -> int:
    if args.demo:
        os.environ["TOOLS_MOCK"] = "1"
        chat_fn: ChatFn = RuleBasedLLM().chat
    else:
        try:
            client = LLMClient.from_env(model=args.model, dsh_account=args.dsh_account)
        except LLMConfigError as exc:
            print(f"配置错误：{exc}", file=sys.stderr)
            return 2
        chat_fn = client.chat

    provider = make_provider(args.mode)
    start = getattr(provider, "start", None)
    close = getattr(provider, "close", None)
    if start is not None:
        await start()

    try:
        if args.question:
            trajectory = await run_one(provider, args.question, chat_fn, args.max_steps, args.mode)
            render(trajectory, as_json=args.json)
            return 0

        print(f"week09 Agent（mode={args.mode}，max_steps={args.max_steps}）。输入 exit 退出。")
        while True:
            try:
                question = input("你> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if question.lower() in {"exit", "quit", "q"}:
                break
            if not question:
                continue
            trajectory = await run_one(provider, question, chat_fn, args.max_steps, args.mode)
            render(trajectory, as_json=args.json)
            print()
        return 0
    finally:
        if close is not None:
            await close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="week09：一个 harness，三种工具接法")
    parser.add_argument("question", nargs="?", help="要问的问题；省略则进入交互模式")
    parser.add_argument("--mode", choices=["fc", "cli", "mcp"], default="fc", help="工具接法，默认 fc")
    parser.add_argument("--max-steps", type=int, default=8, help="最大工具轮数，默认 8")
    parser.add_argument("--demo", action="store_true", help="用规则化 FakeLLM + 录制数据离线演示")
    parser.add_argument("--json", action="store_true", help="输出完整 trajectory JSON")
    parser.add_argument("--dsh-account", action="store_true", help="从 ~/.dsh 自动读取 DSH grant token")
    parser.add_argument("--model", default=os.getenv("LLM_MODEL", "deepseek-flash"), help="模型名")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return asyncio.run(main_async(args))
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
