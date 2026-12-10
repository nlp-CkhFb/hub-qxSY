"""MCP client transport: one subprocess, one ClientSession, same tool schemas."""

from __future__ import annotations

import json
import os
import sys
import time
from contextlib import AsyncExitStack
from pathlib import Path
from typing import Any

from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client

from common.types import ToolResult

ROOT = Path(__file__).resolve().parents[2]
SERVER = Path(__file__).with_name("server.py")


class McpProvider:
    def __init__(self) -> None:
        self._stack: AsyncExitStack | None = None
        self._session: ClientSession | None = None
        self._tools: list[Any] = []

    async def start(self) -> None:
        self._stack = AsyncExitStack()
        params = StdioServerParameters(
            command=sys.executable,
            args=[str(SERVER)],
            env=dict(os.environ),  # critical: stdio_client does not inherit by default
            cwd=str(ROOT),
            encoding="utf-8",
            encoding_error_handler="replace",
        )
        read, write = await self._stack.enter_async_context(stdio_client(params))
        self._session = await self._stack.enter_async_context(ClientSession(read, write))
        await self._session.initialize()
        listed = await self._session.list_tools()
        self._tools = list(listed.tools)

    async def close(self) -> None:
        if self._stack is not None:
            await self._stack.aclose()
        self._stack = None
        self._session = None
        self._tools = []

    def openai_tools(self) -> list[dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description or "",
                    "parameters": tool.input_schema,
                },
            }
            for tool in self._tools
        ]

    async def call(self, tool_name: str, args: dict[str, Any]) -> ToolResult:
        if self._session is None:
            return ToolResult.failure(
                "【MCP】执行失败：MCP session 尚未启动。可以尝试：先调用 start()。",
                "exec_error",
            )
        started = time.perf_counter()
        try:
            result = await self._session.call_tool(tool_name, args)
        except Exception as exc:  # noqa: BLE001
            return ToolResult.failure(
                f"【MCP】执行失败：{type(exc).__name__}: {exc}\n可以尝试：检查 MCP server 是否仍在运行。",
                "exec_error",
                latency_ms=int((time.perf_counter() - started) * 1000),
            )

        texts = [item.text for item in getattr(result, "content", []) if hasattr(item, "text")]
        text = "\n".join(texts).strip()
        elapsed = int((time.perf_counter() - started) * 1000)
        if not text:
            return ToolResult.failure(
                "【MCP】执行失败：MCP server 返回了空内容。可以尝试：重试一次。",
                "empty",
                latency_ms=elapsed,
            )

        try:
            payload = json.loads(text)
            if not isinstance(payload, dict):
                raise ValueError("不是 JSON 对象")
            if payload.get("ok"):
                return ToolResult.success(
                    str(payload.get("content", "")),
                    data=payload.get("data"),
                    latency_ms=elapsed,
                    meta={"transport": "mcp", "tool": tool_name},
                )
            return ToolResult.failure(
                str(payload.get("content", "")),
                str(payload.get("error_type", "exec_error")),
                data=payload.get("data"),
                latency_ms=elapsed,
                meta={"transport": "mcp", "tool": tool_name},
            )
        except (ValueError, TypeError):
            return ToolResult.success(
                text,
                latency_ms=elapsed,
                meta={"transport": "mcp", "tool": tool_name, "unstructured": True},
            )
