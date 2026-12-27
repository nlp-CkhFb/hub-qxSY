"""
面向项目体检与三层 Skill 按需加载的 ToolProvider 实现。

遵循第 11 周课程工具设计规范：
1. 工具描述简明，参数少、默认值友好，降低 3B 本地模型传参出错率；
2. 每次返回控制长度上限，并显式区分 ok / error_type / latency_ms；
3. 集成 load_skill（Tier 2）、read_skill_ref（Tier 3）与 recall_result（外置结果取回）。
"""

from __future__ import annotations

import time
from pathlib import Path

from skills import registry as skill_registry
from skills.project_resume_audit.scripts.scan_repo import (
    SKIP_DIRS,
    TEXT_EXTS,
    format_scan_summary,
    scan_repository,
)

MAX_RETURN_CHARS = 3500


def _clip(text: str, limit: int = MAX_RETURN_CHARS) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n...（输出已截断，原长 {len(text)} 字）"


class AuditToolProvider:
    """项目审计与三层 Skill 加载工具提供器。"""

    name = "audit_tools"

    def __init__(self, default_target: str | None = None):
        self.default_target = str(Path(default_target).resolve()) if default_target else None
        self._result_store = None

    def bind_result_store(self, store) -> None:
        self._result_store = store

    def openai_tools(self) -> list[dict]:
        return [
            {
                "type": "function",
                "function": {
                    "name": "load_skill",
                    "description": "按技能名加载第 2 层 SKILL.md 完整执行规程与输出格式要求。",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "skill_name": {"type": "string", "description": "技能名称，例如 project_resume_audit"}
                        },
                        "required": ["skill_name"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "read_skill_ref",
                    "description": "按需读取技能 第 3 层 references/ 下的细则文档（如 hygiene_checklist.md 或 resume_rubric.md）。",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "skill": {"type": "string", "description": "技能名称"},
                            "ref_name": {"type": "string", "description": "参考文件名，如 resume_rubric.md"},
                        },
                        "required": ["skill", "ref_name"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "scan_project",
                    "description": "只读扫描目标项目目录，返回结构概览、缺失开源文件、硬编码/密钥线索及文档量化指标线索。",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "target_dir": {"type": "string", "description": "目标项目目录路径"}
                        },
                        "required": ["target_dir"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "read_project_file",
                    "description": "按行范围只读查看项目内指定文件的内容（带行号）。",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "file_path": {"type": "string", "description": "文件绝对路径或相对 target_dir 的路径"},
                            "start_line": {"type": "integer", "description": "起始行号（默认 1）"},
                            "end_line": {"type": "integer", "description": "结束行号（默认 100）"},
                        },
                        "required": ["file_path"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "search_project_text",
                    "description": "在项目文本文件中搜索指定关键词，返回匹配的文件路径与行号。",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "target_dir": {"type": "string", "description": "待搜索目录路径"},
                            "pattern": {"type": "string", "description": "要搜索的关键词（不区分大小写）"},
                        },
                        "required": ["target_dir", "pattern"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "recall_result",
                    "description": "当上下文压缩把历史工具结果外置成句柄（如 res_001）时，按句柄取回原文。",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "handle": {"type": "string", "description": "句柄编号，如 res_001"}
                        },
                        "required": ["handle"],
                    },
                },
            },
        ]

    def _resolve_file(self, raw_path: str) -> Path:
        p = Path(raw_path)
        if not p.is_absolute() and self.default_target:
            p = Path(self.default_target) / raw_path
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

        if tool_name == "load_skill":
            name = (args.get("skill_name") or args.get("name") or "").strip()
            body = skill_registry.load(name)
            if body is None:
                avail = [s["name"] for s in skill_registry.list_skills()]
                return fail(f"未找到技能 {name!r}，可用技能：{avail}", "not_found")
            next_hint = (
                "\n\n[Harness 提示] 技能规程已加载完毕。"
                f"请立即调用 scan_project(target_dir={self.default_target!r}) 扫描真实项目，切勿直接猜测内容。"
                if self.default_target
                else "\n\n[Harness 提示] 技能规程已加载完毕，请立即调用 scan_project 获取真实项目信息。"
            )
            return ok(f"【已加载技能 {name}（Tier-2 正文）】\n{body}{next_hint}")

        if tool_name == "read_skill_ref":
            skill = (args.get("skill") or "").strip()
            ref_name = (args.get("ref_name") or "").strip()
            ref_text = skill_registry.load_reference(skill, ref_name)
            if ref_text is None:
                return fail(f"未找到参考文档：{skill}/references/{ref_name}", "not_found")
            return ok(f"【已加载按需参考 {skill}/{ref_name}（Tier-3）】\n{ref_text}")

        if tool_name == "scan_project":
            target = (args.get("target_dir") or self.default_target or "").strip()
            if not target:
                return fail("缺少 target_dir 参数", "invalid_args")
            report = scan_repository(target)
            if not report.get("ok"):
                return fail(report.get("error", "扫描失败"), "not_found")
            return ok(format_scan_summary(report))

        if tool_name == "read_project_file":
            raw_path = (args.get("file_path") or "").strip()
            if not raw_path:
                return fail("缺少 file_path 参数", "invalid_args")
            fpath = self._resolve_file(raw_path)
            if not fpath.is_file():
                return fail(f"文件不存在：{raw_path}", "not_found")
            start = max(1, int(args.get("start_line") or 1))
            end = max(start, int(args.get("end_line") or (start + 99)))
            # 防止一次拉取上千行爆掉本地模型窗口
            if end - start > 119:
                end = start + 119
            lines = fpath.read_text(encoding="utf-8", errors="ignore").splitlines()
            total = len(lines)
            slice_lines = lines[start - 1:end]
            numbered = [f"{idx}: {line}" for idx, line in enumerate(slice_lines, start=start)]
            header = f"文件：{fpath.name}（共 {total} 行，展示 {start}-{min(end, total)} 行）"
            return ok(header + "\n" + "\n".join(numbered))

        if tool_name == "search_project_text":
            target = (args.get("target_dir") or self.default_target or "").strip()
            pattern = (args.get("pattern") or "").strip()
            if not target or not pattern:
                return fail("缺少 target_dir 或 pattern 参数", "invalid_args")
            root = Path(target).resolve()
            if not root.is_dir():
                return fail(f"目录不存在：{target}", "not_found")
            needle = pattern.lower()
            hits = []
            for p in sorted(root.rglob("*")):
                if any(part in SKIP_DIRS for part in p.parts):
                    continue
                if not p.is_file() or p.suffix.lower() not in TEXT_EXTS:
                    continue
                if p.stat().st_size > 256 * 1024:
                    continue
                for lineno, line in enumerate(p.read_text(encoding="utf-8", errors="ignore").splitlines(), start=1):
                    if needle in line.lower():
                        rel = p.relative_to(root).as_posix()
                        hits.append(f"{rel}:{lineno}: {line.strip()[:100]}")
                        if len(hits) >= 15:
                            break
                if len(hits) >= 15:
                    break
            if not hits:
                return ok(f"未在 {root.name} 中搜索到关键词 {pattern!r}")
            return ok(f"关键词 {pattern!r} 搜索结果（至多 15 条）：\n" + "\n".join(hits))

        if tool_name == "recall_result":
            handle = (args.get("handle") or "").strip()
            if not self._result_store:
                return fail("当前会话未启用外部 ResultStore", "not_supported")
            item = self._result_store.get(handle)
            if not item:
                return fail(f"句柄不存在或已过期：{handle}", "not_found")
            src_tool, full_content = item
            return ok(f"【取回外置结果 {handle}（来自 {src_tool}）】\n{full_content}")

        return fail(f"未知工具名：{tool_name}", "unknown_tool")
