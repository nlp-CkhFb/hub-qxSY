"""
CLI 模式：只给模型一个工具 `run_cli(command)`，让它自己拼命令行。

教学价值：schema 帮不上忙了（参数靠模型自己拼），且安全边界要自己划
（子命令白名单 + 不用 shell=True）。
"""

import shlex
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
TOOLCLI = PROJECT_ROOT / "modes" / "cli" / "toolcli.py"

sys.path.insert(0, str(PROJECT_ROOT))

from harness.react import Emit, run_agent  # noqa: E402

# 白名单：只有这些子命令允许执行
ALLOWED_SUBCOMMANDS = {"add", "subtract", "multiply", "divide", "power", "sqrt"}

CLI_TOOL_SPEC = {
    "type": "function",
    "function": {
        "name": "run_cli",
        "description": (
            "执行一条计算器命令，返回命令输出。可用子命令与参数如下：\n"
            "  add --a <数字> --b <数字>              加法\n"
            "  subtract --a <数字> --b <数字>         减法（a - b）\n"
            "  multiply --a <数字> --b <数字>         乘法\n"
            "  divide --a <数字> --b <数字>           除法（a ÷ b，b 不能为 0）\n"
            "  power --base <数字> --exponent <数字>  乘方（base 的 exponent 次方）\n"
            "  sqrt --value <数字>                    开平方（value 必须非负）\n"
            "只支持以上子命令，不支持管道、重定向与其他 shell 语法。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "command": {
                    "type": "string",
                    "description": "完整命令（不含可执行文件名），例如 add --a 3 --b 5",
                }
            },
            "required": ["command"],
        },
    },
}


class CliProvider:
    name = "cli"

    def openai_tools(self) -> list[dict]:
        return [CLI_TOOL_SPEC]

    async def call(self, tool_name: str, args: dict) -> dict:
        started = time.perf_counter()

        if tool_name != "run_cli":
            return {"ok": False, "content": f"CLI 模式只提供 run_cli，收到 {tool_name}",
                    "error_type": "exec_error", "latency_ms": 0}

        raw = (args.get("command") or "").strip()
        if not raw:
            return {"ok": False, "content": "command 不能为空",
                    "error_type": "exec_error", "latency_ms": 0}

        try:
            argv = shlex.split(raw)
        except ValueError as e:
            return {"ok": False, "content": f"命令解析失败：{e}",
                    "error_type": "exec_error", "latency_ms": 0}

        sub = argv[0] if argv else ""
        if sub not in ALLOWED_SUBCOMMANDS:
            elapsed = int((time.perf_counter() - started) * 1000)
            return {
                "ok": False,
                "content": (f"命令被拒绝：`{sub}` 不在白名单内。"
                            f"可用子命令：{', '.join(sorted(ALLOWED_SUBCOMMANDS))}"),
                "error_type": "exec_error",
                "latency_ms": elapsed,
            }

        try:
            proc = subprocess.run(
                [sys.executable, str(TOOLCLI), *argv],
                capture_output=True, timeout=45, text=True, encoding="utf-8", errors="replace",
            )
        except subprocess.TimeoutExpired:
            elapsed = int((time.perf_counter() - started) * 1000)
            return {"ok": False, "content": "命令执行超时（45 秒）",
                    "error_type": "timeout", "latency_ms": elapsed}

        elapsed = int((time.perf_counter() - started) * 1000)
        out = (proc.stdout or "").strip()
        err = (proc.stderr or "").strip()

        if proc.returncode != 0:
            etype = "exec_error"
            if "error_type=empty" in err:
                etype = "empty"
            elif "error_type=timeout" in err:
                etype = "timeout"
            return {"ok": False, "content": out or err, "error_type": etype, "latency_ms": elapsed}

        return {"ok": True, "content": out, "error_type": None, "latency_ms": elapsed}


async def run(question: str, emit: Emit | None = None, max_steps: int = 8):
    return await run_agent(question, CliProvider(), max_steps=max_steps, emit=emit)
