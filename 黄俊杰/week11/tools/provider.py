"""课程 harness 的 ToolProvider：3 个只读自检工具。"""

import subprocess
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]


def _safe(path):
    p = (REPO_ROOT / path).resolve()
    if p != REPO_ROOT and REPO_ROOT not in p.parents:
        return None
    return p


def list_files(path):
    p = _safe(path)
    if p is None:
        return False, "路径越界：只能看仓库目录", "invalid_args"
    if not p.exists():
        return False, f"目录不存在：{path}", "not_found"
    if p.is_file():
        return True, f"{path}\t{p.stat().st_size}", None
    files = sorted(x for x in p.rglob("*") if x.is_file())
    lines = [f"{x.relative_to(REPO_ROOT).as_posix()}\t{x.stat().st_size}" for x in files[:200]]
    if len(files) > 200:
        lines.append(f"... 共 {len(files)} 个文件")
    return True, "\n".join(lines), None


def read_file(path, max_chars=20000):
    p = _safe(path)
    if p is None:
        return False, "路径越界：只能读仓库目录", "invalid_args"
    if not p.is_file():
        return False, f"文件不存在：{path}", "not_found"
    try:
        return True, p.read_text(encoding="utf-8")[:max_chars], None
    except Exception as e:
        return False, f"读取失败：{e}", "read_error"


def git_status():
    try:
        branch = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "branch", "--show-current"],
            capture_output=True, text=True, timeout=20).stdout.strip()
        status = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "status", "--short"],
            capture_output=True, text=True, timeout=20).stdout.strip()
        return True, f"branch: {branch}\nstatus:\n{status or '(clean)'}", None
    except Exception as e:
        return False, f"git 检查失败：{e}", "git_error"


SCHEMAS = [
    {"type": "function", "function": {
        "name": "list_files", "description": "列出目录下的文件与大小",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string", "description": "相对仓库根的目录"}},
            "required": ["path"]}}},
    {"type": "function", "function": {
        "name": "read_file", "description": "读取仓库内文本文件",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string", "description": "相对仓库根的文件路径"}},
            "required": ["path"]}}},
    {"type": "function", "function": {
        "name": "git_status", "description": "查看当前分支和工作区状态",
        "parameters": {"type": "object", "properties": {}}}},
]

IMPLS = {"list_files": list_files, "read_file": read_file, "git_status": git_status}


class HomeworkProvider:
    name = "function_call"

    def openai_tools(self):
        return SCHEMAS

    async def call(self, tool_name, args):
        t0 = time.perf_counter()
        fn = IMPLS.get(tool_name)
        if fn is None:
            return {"ok": False, "content": f"未知工具：{tool_name}",
                    "error_type": "exec_error", "latency_ms": 0}
        try:
            ok, content, error_type = fn(**args)
        except TypeError as e:
            ok, content, error_type = False, f"参数不匹配：{e}", "invalid_args"
        except Exception as e:
            ok, content, error_type = False, f"{type(e).__name__}: {e}", "exec_error"
        return {"ok": ok, "content": content, "error_type": error_type,
                "latency_ms": int((time.perf_counter() - t0) * 1000)}
