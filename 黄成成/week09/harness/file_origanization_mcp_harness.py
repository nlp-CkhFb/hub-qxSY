import asyncio
import json
import os
import sys
import threading

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.client.streamable_http import streamable_http_client

# 本地 MCP server 脚本默认路径（本文件位于 week09/harness/ 下）
DEFAULT_MCP_SERVER = os.path.join(
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..")),
    "mcp",
    "file_origanization_mcp_server.py",
)

# 模型侧的 action -> 本地 MCP server 暴露的工具名
ACTION_TO_MCP_TOOL = {
    "list_files": "list_files",
    "create_directory": "create_directory",
    "move_file": "move_file",
}


class FileOrganizationMcpHarness:
    """
    MCP 调用方式：作为 MCP 客户端连接 file-organization MCP server。

    支持两种连接方式：
      - stdio（默认）：按需 spawn 一个本地 server 子进程，无需用户手动启动；
      - http：连接一个已经启动的 streamable-http MCP server（如
        python mcp/file_origanization_mcp_server.py --transport http）。

    背景线程里常驻一个 asyncio 事件循环与一个长连接会话（后台守护线程），
    对外提供与 FileOrganizationHarness.call_command / call_function 完全一致的
    同步调用接口 call(function_name, arguments, cwd)，返回结构也完全一致：
    {"ok": bool, "content": str, "exit_code": int, "latency_ms": int}。
    这样 service 侧的业务流程无需任何差异化处理即可切换到 MCP 链路。
    """

    def __init__(self, server_script: str = None, server_url: str = None, python_command: str = None):
        """
        :param server_script: 本地 MCP server 脚本的绝对路径（stdio 方式）。
        :param server_url: 已运行的 streamable-http MCP server 地址，如
            "http://127.0.0.1:8000/mcp"。传入则走 http 方式，忽略 server_script。
        :param python_command: 启动 server 使用的 python 解释器，默认当前 sys.executable。
        """
        self.server_script = server_script or DEFAULT_MCP_SERVER
        self.server_url = server_url
        self.python_command = python_command or sys.executable
        self.use_http = bool(self.server_url)
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._session: ClientSession | None = None
        self._conn_ctx = None
        self._ready = threading.Event()
        self._error: Exception | None = None

    # ---------------- 生命周期 ----------------

    def start(self):
        """建立与 MCP server 的连接。可重复调用，幂等。"""
        if self._thread and self._thread.is_alive():
            return
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._run_loop, daemon=True, name="mcp-client-loop")
        self._thread.start()
        if not self._ready.wait(timeout=60):
            raise RuntimeError(f"[mcp] {'http' if self.use_http else 'stdio'} MCP server 启动/连接超时")
        if self._error:
            raise RuntimeError(f"[mcp] MCP server 连接失败: {self._error}")

    def _run_loop(self):
        asyncio.set_event_loop(self._loop)
        try:
            self._loop.run_until_complete(self._connect())
        except Exception as exc:  # noqa: BLE001
            self._error = exc
        finally:
            self._ready.set()
        try:
            self._loop.run_forever()
        finally:
            try:
                self._loop.run_until_complete(self._disconnect())
            except Exception:  # noqa: BLE001
                pass
            self._loop.close()

    async def _connect(self):
        if self.use_http:
            # http 方式：连接已启动的 streamable-http server，不随客户端关闭而杀掉服务
            self._conn_ctx = streamable_http_client(self.server_url, terminate_on_close=False)
            read_stream, write_stream = await self._conn_ctx.__aenter__()
        else:
            # stdio 方式：spawn 本地 server 子进程
            params = StdioServerParameters(
                command=self.python_command,
                args=[self.server_script],
                env={**os.environ, "PYTHONIOENCODING": "utf-8"},
                cwd=os.getcwd(),
                encoding="utf-8",
            )
            self._conn_ctx = stdio_client(params)
            read_stream, write_stream = await self._conn_ctx.__aenter__()
        self._session = ClientSession(read_stream, write_stream)
        await self._session.__aenter__()
        await self._session.initialize()

    async def _disconnect(self):
        if self._session:
            await self._session.__aexit__(None, None, None)
            self._session = None
        if self._conn_ctx:
            await self._conn_ctx.__aexit__(None, None, None)
            self._conn_ctx = None

    def close(self):
        if not self._loop or not self._thread:
            return
        try:
            async def _stop():
                await self._disconnect()
                self._loop.stop()

            asyncio.run_coroutine_threadsafe(_stop(), self._loop).result(timeout=15)
            self._thread.join(timeout=10)
        except Exception:  # noqa: BLE001
            pass
        self._loop = None
        self._thread = None

    # ---------------- 同步调用接口（与 call_command / call_function 对齐） ----------------

    def call(self, function_name, arguments, cwd: str = None) -> dict:
        self.start()
        action = str(arguments.get("action") or "") if isinstance(arguments, dict) else ""
        tool_name = ACTION_TO_MCP_TOOL.get(action)
        if not tool_name:
            return {"ok": False, "content": f"不支持的操作: {action}", "exit_code": 1, "latency_ms": 0}

        tool_args = {"root": cwd or os.getcwd()}
        if isinstance(arguments, dict):
            if arguments.get("directory"):
                tool_args["directory"] = arguments["directory"]
            if arguments.get("file_name"):
                tool_args["file_name"] = arguments["file_name"]

        future = asyncio.run_coroutine_threadsafe(self._call_tool_async(tool_name, tool_args), self._loop)
        try:
            return future.result(timeout=60)
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "content": f"MCP 调用失败: {exc}", "exit_code": 1, "latency_ms": 0}

    async def _call_tool_async(self, tool_name: str, tool_args: dict) -> dict:
        result = await self._session.call_tool(tool_name, tool_args)
        texts = "".join(
            getattr(item, "text", "") for item in getattr(result, "content", []) if hasattr(item, "text")
        )
        try:
            return json.loads(texts)
        except Exception:  # noqa: BLE001
            return {"ok": False, "content": texts or f"MCP 返回异常: {result}", "exit_code": 1, "latency_ms": 0}