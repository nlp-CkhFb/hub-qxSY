"""
MCP Server：把同一套计算器工具以 MCP 协议暴露出去（stdio JSON-RPC）。

MCP 的价值：工具不再是写进 prompt 的 schema，而是独立进程声明的能力清单，
客户端连上 list_tools 自动发现。加工具只改这个 server，Agent 侧一行不动。

限制：MCP 返回默认只有文本，所以把 ok / error_type / content 一起序列化成
JSON 字符串传出去，客户端再解析回来，避免失败态在协议层丢失。
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from mcp.server.fastmcp import FastMCP  # noqa: E402

from tools import registry  # noqa: E402

import logging  # noqa: E402
logging.getLogger("mcp").setLevel(logging.WARNING)

mcp = FastMCP("calculator-tools")


def _wrap(name: str, args: dict) -> str:
    r = registry.dispatch(name, args)
    return json.dumps(
        {"ok": r.get("ok"), "error_type": r.get("error_type"), "content": r.get("content", "")},
        ensure_ascii=False,
    )


@mcp.tool()
def add(a: float, b: float) -> str:
    """计算两个数的和。"""
    return _wrap("add", {"a": a, "b": b})


@mcp.tool()
def subtract(a: float, b: float) -> str:
    """计算 a 减 b。"""
    return _wrap("subtract", {"a": a, "b": b})


@mcp.tool()
def multiply(a: float, b: float) -> str:
    """计算两个数的乘积。"""
    return _wrap("multiply", {"a": a, "b": b})


@mcp.tool()
def divide(a: float, b: float) -> str:
    """计算 a 除以 b，b 不能为 0。"""
    return _wrap("divide", {"a": a, "b": b})


@mcp.tool()
def power(base: float, exponent: float) -> str:
    """计算 base 的 exponent 次方。"""
    return _wrap("power", {"base": base, "exponent": exponent})


@mcp.tool()
def sqrt(value: float) -> str:
    """计算非负数的平方根。"""
    return _wrap("sqrt", {"value": value})


if __name__ == "__main__":
    mcp.run()
