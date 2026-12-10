"""The CLI transport.

The model gets exactly one tool: ``run_cli(command)``.  A subprocess parses the
command with argparse, dispatches to the same registry, and returns a JSON
envelope so the harness can preserve ``ok`` / ``error_type`` instead of losing
them in a wall of text.
"""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from common.types import ToolResult
from tools import registry
from tools.base import make_object_schema
from tools.messages import fail_block, param_block

ROOT = Path(__file__).resolve().parents[2]
TOOLCLI = Path(__file__).with_name("toolcli.py")
CLI_NAMES = {spec.cli_name: spec.name for spec in registry.ALL_SPECS}
_TIMEOUT_SECONDS = 45


def _usage_text() -> str:
    return "\n".join(f"- {spec.cli_name}: {spec.cli_usage()}" for spec in registry.ALL_SPECS)


class CliProvider:
    def openai_tools(self) -> list[dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": "run_cli",
                    "description": (
                        "在本机运行一条工具 CLI 命令。命令的第一个词必须是下列子命令之一；"
                        "参数用 --flag value 形式，包含空格的字符串请用双引号。\n"
                        + _usage_text()
                    ),
                    "parameters": make_object_schema(
                        {
                            "command": {
                                "type": "string",
                                "description": '完整命令，例如：calc --expression "(12+8)*3"',
                            }
                        },
                        ["command"],
                    ),
                },
            }
        ]

    async def call(self, tool_name: str, args: dict[str, Any]) -> ToolResult:
        if tool_name != "run_cli":
            return ToolResult.failure(
                fail_block("CLI", f"CLI 模式只有 run_cli，没有 {tool_name!r}", next_steps=["改用 run_cli"]),
                "invalid_args",
            )
        command = args.get("command")
        if not isinstance(command, str) or not command.strip():
            return ToolResult.failure(
                param_block("run_cli", "command", "非空命令字符串", command, 'calc --expression "2+2"'),
                "invalid_args",
            )
        command = command.strip()
        try:
            tokens = shlex.split(command, posix=True)
        except ValueError as exc:
            return ToolResult.failure(
                param_block("run_cli", "command", f"可被 shell 拆分的命令：{exc}", command, 'calc --expression "2+2"'),
                "invalid_args",
            )
        if not tokens:
            return ToolResult.failure(
                param_block("run_cli", "command", "非空命令", command, 'calc --expression "2+2"'),
                "invalid_args",
            )
        subcommand = tokens[0]
        if subcommand not in CLI_NAMES:
            return ToolResult.failure(
                param_block(
                    "run_cli",
                    "command",
                    f"子命令必须是 {', '.join(sorted(CLI_NAMES))} 之一",
                    subcommand,
                    'calc --expression "2+2"',
                ),
                "invalid_args",
            )

        env = dict(os.environ)
        env["TOOLCLI_JSON"] = "1"
        # Windows 控制台默认可能是 GBK；子进程必须显式写 UTF-8，
        # 否则父进程按 UTF-8 解码会把中文变成 U+FFFD。
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONUTF8"] = "1"
        started = time.perf_counter()
        try:
            completed = subprocess.run(
                [sys.executable, str(TOOLCLI), *tokens],
                cwd=str(ROOT),
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=_TIMEOUT_SECONDS,
            )
        except subprocess.TimeoutExpired:
            return ToolResult.failure(
                fail_block(
                    "CLI",
                    f"命令超时（{_TIMEOUT_SECONDS}s）：{command}",
                    next_steps=["缩小查询范围", "稍后重试"],
                ),
                "timeout",
            )
        except OSError as exc:
            return ToolResult.failure(
                fail_block("CLI", f"无法启动子进程：{exc}", next_steps=["检查 Python 路径"]),
                "exec_error",
            )

        elapsed = int((time.perf_counter() - started) * 1000)
        if completed.returncode != 0:
            detail = (completed.stderr or completed.stdout or "").strip()
            return ToolResult.failure(
                fail_block(
                    "CLI",
                    f"命令退出码 {completed.returncode}：{detail[-500:]}",
                    next_steps=["检查 --flag 拼写", "用 toolcli.py 的 --help 查看用法"],
                ),
                "invalid_args" if completed.returncode == 2 else "exec_error",
                meta={"transport": "cli", "command": command, "tool_name": CLI_NAMES[subcommand]},
                latency_ms=elapsed,
            )

        try:
            payload = json.loads(completed.stdout)
            if not isinstance(payload, dict):
                raise ValueError("JSON 不是对象")
            result = (
                ToolResult.success(
                    str(payload.get("content", "")),
                    data=payload.get("data"),
                    latency_ms=int(payload.get("latency_ms", elapsed)),
                )
                if payload.get("ok")
                else ToolResult.failure(
                    str(payload.get("content", "")),
                    str(payload.get("error_type", "exec_error")),
                    data=payload.get("data"),
                    latency_ms=int(payload.get("latency_ms", elapsed)),
                )
            )
        except (ValueError, TypeError) as exc:
            return ToolResult.failure(
                fail_block(
                    "CLI",
                    f"子进程输出不是合法 JSON：{exc}；输出：{completed.stdout[:300]}",
                    next_steps=["检查 toolcli.py 是否打印了额外内容"],
                ),
                "exec_error",
            )

        result.meta.update({"transport": "cli", "command": command, "tool_name": CLI_NAMES[subcommand]})
        result.latency_ms = result.latency_ms or elapsed
        return result
