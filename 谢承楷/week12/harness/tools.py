"""
只读工作区文件侦察工具集（主 Agent 与 Subagent 共享底座，支持路径限制与长度截断）。
"""

from __future__ import annotations

import html
import json
import re
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

SKIP_DIRS = {
    ".git", "__pycache__", ".pytest_cache", ".mypy_cache", "node_modules",
    ".venv", "venv", "outputs", "dist", "build", "hub-qxSY",
}

TEXT_EXTS = {
    ".py", ".js", ".ts", ".html", ".css", ".md", ".txt", ".json",
    ".yaml", ".yml", ".toml", ".ps1", ".sh", ".example", ".ini", ".cfg",
}

MAX_CHARS = 2800


def _clip(text: str, limit: int = MAX_CHARS) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n...（内容已截断，原长 {len(text)} 字）"


class WorkspaceToolSet:
    """面向代码/文档调研的只读工具集，严禁任何写删操作。"""

    def __init__(self, default_root: str | None = None):
        self.default_root = str(Path(default_root).resolve()) if default_root else str(Path.cwd().resolve())

    def openai_tools(self) -> list[dict]:
        return [
            {
                "type": "function",
                "function": {
                    "name": "list_dir",
                    "description": "列出指定目录下一级文件与子目录（自动跳过缓存目录）。",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "dir_path": {"type": "string", "description": "目标目录路径（留空则使用默认项目目录）"}
                        },
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "read_file_lines",
                    "description": "按行范围只读查看文本文件内容（带行号，单次最多 80 行）。",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "file_path": {"type": "string", "description": "文件绝对路径或相对于默认目录的路径"},
                            "start_line": {"type": "integer", "description": "起始行号（默认 1）"},
                            "end_line": {"type": "integer", "description": "结束行号（默认 80）"},
                        },
                        "required": ["file_path"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "search_text",
                    "description": "在本地项目文件夹的源码/文本文件中搜索关键词（仅用于查本地代码，不要用于查新闻或联网信息）。",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "dir_path": {"type": "string", "description": "要搜索的本地目录路径"},
                            "keyword": {"type": "string", "description": "要搜索的关键词（不区分大小写）"},
                        },
                        "required": ["keyword"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "web_search",
                    "description": "联网搜索公开新闻、近期热点或百科信息（返回标题、时间、来源与链接）。查新闻或外部实时事实时使用此工具。",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {"type": "string", "description": "联网搜索关键词，如 香港 近期新闻 或 DeepSeek R1"},
                            "max_results": {"type": "integer", "description": "最多返回条数（默认 5，上限 8）"},
                        },
                        "required": ["query"],
                    },
                },
            },
        ]

    def _resolve_dir(self, raw_dir: str | None) -> Path:
        raw = (raw_dir or "").strip()
        if not raw:
            return Path(self.default_root).resolve()
        p = Path(raw)
        if not p.is_absolute():
            p = Path(self.default_root) / raw
        return p.resolve()

    def _resolve_file(self, raw_file: str) -> Path:
        p = Path(raw_file.strip())
        if not p.is_absolute():
            p = Path(self.default_root) / raw_file.strip()
        return p.resolve()

    def call(self, tool_name: str, args: dict) -> dict:
        t0 = time.perf_counter()

        def ok(content: str) -> dict:
            return {
                "ok": True,
                "content": _clip(content),
                "error_type": None,
                "latency_ms": int((time.perf_counter() - t0) * 1000),
            }

        def fail(msg: str, err_type: str = "tool_error") -> dict:
            return {
                "ok": False,
                "content": msg,
                "error_type": err_type,
                "latency_ms": int((time.perf_counter() - t0) * 1000),
            }

        if tool_name == "list_dir":
            d = self._resolve_dir(args.get("dir_path"))
            if not d.is_dir():
                return fail(f"目录不存在：{d}", "not_found")
            entries = sorted(
                (p.name + ("/" if p.is_dir() else f" ({p.stat().st_size}B)"))
                for p in d.iterdir()
                if p.name not in SKIP_DIRS
            )
            if not entries:
                return ok(f"目录 {d} 为空")
            shown = entries[:45]
            extra = f"\n...（仅显示前 45 项，共 {len(entries)} 项）" if len(entries) > 45 else ""
            return ok(f"目录 {d} 内容：\n" + "\n".join(f"- {e}" for e in shown) + extra)

        if tool_name == "read_file_lines":
            raw_f = (args.get("file_path") or "").strip()
            if not raw_f:
                return fail("缺少必填参数 file_path", "invalid_args")
            fpath = self._resolve_file(raw_f)
            if not fpath.is_file():
                return fail(f"文件不存在：{raw_f}（解析为 {fpath}）", "not_found")
            start = max(1, int(args.get("start_line") or 1))
            end = max(start, int(args.get("end_line") or (start + 79)))
            if end - start > 99:
                end = start + 99
            lines = fpath.read_text(encoding="utf-8", errors="ignore").splitlines()
            total = len(lines)
            slice_lines = lines[start - 1:end]
            body = "\n".join(f"{ln}: {txt}" for ln, txt in enumerate(slice_lines, start=start))
            return ok(f"文件 {fpath.name}（总 {total} 行，展示 {start}-{min(end, total)} 行）：\n{body}")

        if tool_name == "search_text":
            keyword = (args.get("keyword") or "").strip()
            if not keyword:
                return fail("缺少必填参数 keyword", "invalid_args")
            d = self._resolve_dir(args.get("dir_path"))
            if not d.is_dir():
                return fail(f"目录不存在：{d}", "not_found")
            needle = keyword.lower()
            hits = []
            for p in sorted(d.rglob("*")):
                if any(part in SKIP_DIRS for part in p.parts):
                    continue
                if not p.is_file() or p.suffix.lower() not in TEXT_EXTS:
                    continue
                if p.stat().st_size > 256 * 1024:
                    continue
                for lineno, line in enumerate(p.read_text(encoding="utf-8", errors="ignore").splitlines(), start=1):
                    if needle in line.lower():
                        hits.append(f"{p.relative_to(d).as_posix()}:{lineno}: {line.strip()[:100]}")
                        if len(hits) >= 12:
                            break
                if len(hits) >= 12:
                    break
            if not hits:
                return ok(f"在 {d.name} 中未找到关键词 {keyword!r}")
            return ok(f"关键词 {keyword!r} 命中（至多 12 条）：\n" + "\n".join(hits))

        if tool_name == "web_search":
            query = (args.get("query") or "").strip()
            if not query:
                return fail("缺少必填参数 query", "invalid_args")
            limit = max(1, min(8, int(args.get("max_results") or 5)))
            return self._do_web_search(query, limit, t0)

        return fail(f"未知工具：{tool_name}", "unknown_tool")

    @staticmethod
    def _do_web_search(query: str, limit: int, t0: float) -> dict:
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
            "Accept-Language": "zh-CN,zh;q=0.9",
        }
        q_enc = urllib.parse.quote(query)
        rss_url = f"https://news.google.com/rss/search?q={q_enc}&hl=zh-CN&gl=CN&ceid=CN:zh-Hans"
        lines: list[str] = []
        errors: list[str] = []

        # 1. 优先查新闻 RSS（带日期、媒体来源）
        try:
            req = urllib.request.Request(rss_url, headers=headers)
            with urllib.request.urlopen(req, timeout=8) as r:
                raw = r.read().decode("utf-8", errors="ignore")
            root = ET.fromstring(raw)
            for idx, it in enumerate(root.findall(".//item")[:limit], start=1):
                title = html.unescape((it.findtext("title") or "").strip())
                pub = (it.findtext("pubDate") or "").strip()
                link = (it.findtext("link") or "").strip()
                desc_raw = html.unescape(it.findtext("description") or "")
                desc = re.sub(r"<[^>]+>", " ", desc_raw)
                desc = re.sub(r"\s+", " ", desc).strip()[:120]
                lines.append(f"{idx}. [{pub}] {title}" + (f"\n   摘要：{desc}" if desc else "") + f"\n   链接：{link}")
        except Exception as e:
            errors.append(f"新闻RSS异常: {e}")

        # 2. 若新闻无结果或请求偏知识百科，补充中文维基百科公开搜索
        if len(lines) < 2:
            wiki_url = f"https://zh.wikipedia.org/w/api.php?action=query&list=search&srsearch={q_enc}&format=json&utf8=1"
            try:
                req = urllib.request.Request(wiki_url, headers=headers)
                with urllib.request.urlopen(req, timeout=8) as r:
                    data = json.loads(r.read().decode("utf-8", errors="ignore"))
                for it in data.get("query", {}).get("search", [])[:max(1, limit - len(lines))]:
                    wtitle = it.get("title", "")
                    snippet = re.sub(r"<[^>]+>", "", html.unescape(it.get("snippet", ""))).strip()[:140]
                    wlink = f"https://zh.wikipedia.org/wiki/{urllib.parse.quote(wtitle)}"
                    lines.append(f"[百科] {wtitle}\n   摘要：{snippet}\n   链接：{wlink}")
            except Exception as e:
                errors.append(f"百科API异常: {e}")

        ms = int((time.perf_counter() - t0) * 1000)
        if lines:
            return {
                "ok": True,
                "content": _clip(f"联网搜索 {query!r} 结果（共 {len(lines)} 条）：\n" + "\n".join(lines)),
                "error_type": None,
                "latency_ms": ms,
            }
        if errors:
            return {
                "ok": False,
                "content": f"联网搜索失败（{'; '.join(errors)}）。请如实告知无法联网，切勿编造新闻。",
                "error_type": "network_error",
                "latency_ms": ms,
            }
        return {
            "ok": True,
            "content": f"未联网搜索到与 {query!r} 相关的公开条目，请换关键词或如实说明。",
            "error_type": None,
            "latency_ms": ms,
        }
