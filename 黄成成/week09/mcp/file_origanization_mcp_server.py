"""本地文件整理 MCP Server。

以 Model Context Protocol（MCP）方式对外暴露文件整理工具，默认走 stdio 传输，
可直接在本地启动，也可以改用 streamable-http 传输。

本地启动（stdio，默认）：
    python mcp/file_origanization_mcp_server.py

以 streamable-http 启动：
    python mcp/file_origanization_mcp_server.py --transport streamable-http
"""
import argparse
import json
import os
import shutil
import sys
import time

# 允许直接以脚本方式运行（python server.py），同时保留 pip 安装/导入的兼容性
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from mcp.server.mcpserver import MCPServer  # mcp 2.x：FastMCP 已更名为 MCPServer

server = MCPServer("file-organization")


def _rel(path: str) -> str:
    """把模型给的路径规整为纯相对名称：剥离盘符、去掉绝对路径前缀，只保留目录/文件名部分。"""
    path = str(path or "").strip().strip('"')
    _, tail = os.path.splitdrive(path)
    path = tail.replace("\\", "/").lstrip("/")
    return path.strip()


def _result(ok: bool, content: str, exit_code: int = 0, started_at: float = None) -> str:
    """统一结果序列化为 JSON 字符串，客户端可直接 json.loads 还原为 result dict。"""
    latency_ms = int((time.perf_counter() - started_at) * 1000) if started_at else 0
    return json.dumps(
        {"ok": ok, "content": content, "exit_code": exit_code, "latency_ms": latency_ms},
        ensure_ascii=False,
    )


@server.tool()
def list_files(root: str, directory: str = ".") -> str:
    """列出目标目录（或其中指定子目录）下的所有条目。"""
    started = time.perf_counter()
    if not root or not os.path.isdir(root):
        return _result(False, f"目标目录不存在: {root}", 1, started)
    directory = _rel(directory) if directory else "."
    out_dir = os.path.join(root, directory) if directory != "." else root
    if not os.path.isdir(out_dir):
        out_dir = root
    try:
        entries = sorted(os.listdir(out_dir))
    except OSError as exc:
        return _result(False, f"无法列出目录内容: {exc}", 1, started)
    if not entries:
        return _result(True, "目录为空", 0, started)
    lines = []
    for entry in entries:
        full = os.path.join(out_dir, entry)
        kind = "DIR" if os.path.isdir(full) else "FILE"
        lines.append(f"{kind}\t{entry}")
    return _result(True, "\n".join(lines), 0, started)


@server.tool()
def create_directory(root: str, directory: str) -> str:
    """在目标目录下创建子目录。"""
    started = time.perf_counter()
    if not root or not os.path.isdir(root):
        return _result(False, f"目标目录不存在: {root}", 1, started)
    directory = _rel(directory)
    if not directory:
        return _result(
            False,
            "directory（目录名）不能为空，请填写要创建的子目录名（如 Documents、Images）",
            1,
            started,
        )
    out_dir = os.path.join(root, directory)
    if os.path.isdir(out_dir):
        return _result(False, f"目录 {directory} 已经存在，不需要重复创建", 1, started)
    try:
        os.makedirs(out_dir)
    except OSError as exc:
        return _result(False, f"创建目录失败: {exc}", 1, started)
    return _result(True, f"目录 {directory} 创建成功", 0, started)


@server.tool()
def move_file(root: str, file_name: str, directory: str = ".") -> str:
    """把目标目录下的一个文件移动到目标目录的某个子目录里。"""
    started = time.perf_counter()
    if not root or not os.path.isdir(root):
        return _result(False, f"目标目录不存在: {root}", 1, started)
    file_name = _rel(file_name)
    directory = _rel(directory) if directory else "."
    if not file_name:
        return _result(False, "file_name（文件名）不能为空", 1, started)
    out_src = os.path.join(root, file_name)
    # 关键校验：源文件必须真实存在于目标目录下，杜绝模型编造不存在的文件
    if not os.path.isfile(out_src):
        return _result(
            False,
            f"文件 {file_name} 在目标目录中不存在，请先调用 list_files 查看真实文件名后再移动",
            1,
            started,
        )
    out_dst = os.path.join(root, directory)
    if not os.path.isdir(out_dst):
        return _result(
            False, f"目标目录 {directory} 不存在，请先调用 create_directory 创建它", 1, started
        )
    try:
        shutil.move(out_src, os.path.join(out_dst, os.path.basename(out_src)))
    except OSError as exc:
        return _result(False, f"移动文件失败: {exc}", 1, started)
    return _result(True, f"文件 {file_name} 已移动到 {directory}/", 0, started)


def main() -> None:
    parser = argparse.ArgumentParser(description="本地文件整理 MCP Server")
    parser.add_argument(
        "--transport",
        choices=["stdio", "streamable-http", "http"],
        default="stdio",
        help="传输方式，默认 stdio（本地客户端子进程）",
    )
    parser.add_argument("--host", default="127.0.0.1", help="streamable-http 监听地址")
    parser.add_argument("--port", type=int, default=8000, help="streamable-http 监听端口")
    args = parser.parse_args()

    if args.transport in ("streamable-http", "http"):
        print(f"[*] file-organization MCP server 已启动: http://{args.host}:{args.port}/mcp", flush=True)
        server.run(transport="streamable-http", host=args.host, port=args.port)
    else:
        print("[*] file-organization MCP server 已启动（stdio）", file=sys.stderr, flush=True)
        server.run(transport="stdio")


if __name__ == "__main__":
    main()