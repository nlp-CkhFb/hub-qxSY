"""Prompt-shaped tool messages.

The single most important idea in this project: a tool's return value is not a
log line, it is the next piece of prompt the model reads.  These builders keep
that prompt consistent: a headline, bullet facts, source/time, and an explicit
next step when something failed.
"""

from __future__ import annotations

from datetime import datetime
from typing import Iterable


def now_str() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def clip(text: object, limit: int = 120) -> str:
    value = str(text).replace("\r", " ").replace("\n", " ").strip()
    value = " ".join(value.split())
    if len(value) <= limit:
        return value
    return value[: max(0, limit - 1)] + "…"


def _bullets(items: Iterable[str] | None) -> list[str]:
    if not items:
        return []
    return [f"- {item}" for item in items if str(item).strip()]


def ok_block(
    tag: str,
    headline: str,
    *,
    items: Iterable[str] | None = None,
    lines: Iterable[str] | None = None,
    source: str | None = None,
    as_of: str | None = None,
    note: str | None = None,
) -> str:
    parts = [f"【{tag}】{headline}"]
    parts.extend(_bullets(items))
    if lines:
        parts.extend(str(line) for line in lines if str(line).strip())
    if source:
        parts.append(f"来源：{source}")
    if as_of:
        parts.append(f"时间：{as_of}")
    if note:
        parts.append(f"说明：{note}")
    return "\n".join(parts)


def empty_block(
    tag: str,
    what: str,
    *,
    reasons: Iterable[str] | None = None,
    next_steps: Iterable[str] | None = None,
) -> str:
    parts = [f"【{tag}】没有找到可用数据：{what}"]
    parts.extend(_bullets(reasons))
    if next_steps:
        parts.append("可以尝试：")
        parts.extend(_bullets(next_steps))
    return "\n".join(parts)


def fail_block(
    tag: str,
    reason: str,
    *,
    next_steps: Iterable[str] | None = None,
) -> str:
    parts = [f"【{tag}】执行失败：{reason}"]
    if next_steps:
        parts.append("可以尝试：")
        parts.extend(_bullets(next_steps))
    return "\n".join(parts)


def param_block(
    tool: str,
    field: str,
    expected: str,
    got: object,
    example: str,
) -> str:
    return "\n".join(
        [
            f"【参数错误】工具 {tool} 的参数 {field} 不合法",
            f"- 期望：{expected}",
            f"- 实际：{clip(got, 160)}",
            f"- 示例：{example}",
            "- 请修正参数后重新调用。",
        ]
    )
