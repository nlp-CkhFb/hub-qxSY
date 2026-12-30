"""
MCP Server：把同一套联网工具以 MCP 协议暴露出去（stdio JSON-RPC）。

MCP 的价值就在这个文件里：工具不再是「写进 prompt 的一大段 schema」，
而是一个独立进程声明出来的能力清单。客户端连上来 list_tools，
就能自动发现这两个联网工具——加工具只需要改这个 server，Agent 侧一行不动。

一个必须讲清楚的限制：**MCP 的返回默认只有文本**。
Function Call 能带结构化的 ok / error_type，MCP 通道里只能塞进字符串。
所以这里把结果序列化成 JSON 字符串传出去，客户端再解析回来。
如果偷懒直接返回 content 文本，失败态信息就丢了——Agent 会把
「查不到」当成「查到了但没内容」，这正是要课上演示的坑。
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from mcp.server.fastmcp import FastMCP  # noqa: E402

from tools import registry  # noqa: E402

import logging  # noqa: E402
logging.getLogger("mcp").setLevel(logging.WARNING)

mcp = FastMCP("subagent-tools")


def _wrap(name: str, args: dict) -> str:
    """统一包装：把 ok / error_type / content 一起序列化，避免失败态在协议层丢失。"""
    r = registry.dispatch(name, args)
    return json.dumps(
        {"ok": r.get("ok"), "error_type": r.get("error_type"), "content": r.get("content", "")},
        ensure_ascii=False,
    )


@mcp.tool()
def web_search(query: str, max_results: int = 5, search_depth: str = "basic",
               topic: str = "general", days: int | None = None) -> str:
    """联网搜索公开网页，返回标题 + 链接 + 摘要，用于最新信息或外部资料。"""
    return _wrap("web_search", {"query": query, "max_results": max_results,
                                "search_depth": search_depth, "topic": topic, "days": days})


@mcp.tool()
def extract_url(urls: list[str], max_chars: int = 1200) -> str:
    """按给定链接读取网页正文原文，用于核对搜索摘要里没写全的细节。"""
    return _wrap("extract_url", {"urls": urls, "max_chars": max_chars})


@mcp.tool()
def dispatch_subagent(task: str, role: str = "资料核查员", max_steps: int = 3) -> str:
    """把独立子任务派发给子代理（只拿白名单工具、最多 1 层），只回收最后结论。"""
    return _wrap("dispatch_subagent", {"task": task, "role": role, "max_steps": max_steps})


if __name__ == "__main__":
    # 默认走 stdio：由客户端拉起进程、通过标准输入输出通信，不需要端口
    mcp.run()
