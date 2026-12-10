"""Text statistics and safe regex extraction."""

from __future__ import annotations

import re
from typing import Any

from common.types import ToolResult
from . import messages
from .base import ToolSpec, make_object_schema

MAX_TEXT_CHARS = 20000
MAX_PATTERN_CHARS = 200


def _text_arg(text: str, tool: str) -> tuple[str, bool]:
    if not isinstance(text, str):
        raise ValueError("text 必须是字符串")
    if len(text) > MAX_TEXT_CHARS:
        return text[:MAX_TEXT_CHARS], True
    return text, False


def text_stats(text: str) -> ToolResult:
    """Count characters, lines, words, Chinese characters, and punctuation."""
    try:
        value, truncated = _text_arg(text, "text_stats")
    except ValueError as exc:
        return ToolResult.failure(
            messages.param_block("text_stats", "text", "字符串", type(text).__name__, "Hello 世界"),
            "invalid_args",
        )

    chars = len(value)
    chars_no_space = len(re.sub(r"\s", "", value))
    lines = value.count("\n") + 1 if value else 0
    english_words = len(re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", value))
    chinese_chars = len(re.findall(r"[\u4e00-\u9fff]", value))
    digits = len(re.findall(r"\d", value))
    punctuation = len(re.findall(r"[^\w\s]", value, flags=re.UNICODE))

    content = messages.ok_block(
        "文本统计",
        f"共 {chars} 个字符，{lines} 行",
        items=[
            f"去空白字符：{chars_no_space}",
            f"英文单词：{english_words}",
            f"汉字：{chinese_chars}",
            f"数字字符：{digits}",
            f"标点/符号：{punctuation}",
        ],
        note="已截断到前 20000 个字符后统计。" if truncated else None,
    )
    return ToolResult.success(
        content,
        data={
            "chars": chars,
            "chars_no_space": chars_no_space,
            "lines": lines,
            "english_words": english_words,
            "chinese_chars": chinese_chars,
            "digits": digits,
            "punctuation": punctuation,
            "truncated": truncated,
        },
    )


def regex_extract(text: str, pattern: str, limit: int = 20) -> ToolResult:
    """Run a regular expression and return matches with positions."""
    if not isinstance(pattern, str) or not pattern:
        return ToolResult.failure(
            messages.param_block("regex_extract", "pattern", "非空正则表达式", pattern, r"\d+"),
            "invalid_args",
        )
    if len(pattern) > MAX_PATTERN_CHARS:
        return ToolResult.failure(
            messages.param_block("regex_extract", "pattern", f"不超过 {MAX_PATTERN_CHARS} 字符", pattern[:60] + "…", r"\d+"),
            "invalid_args",
        )
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 50:
        return ToolResult.failure(
            messages.param_block("regex_extract", "limit", "1 到 50 之间的整数", limit, "20"),
            "invalid_args",
        )
    try:
        value, truncated = _text_arg(text, "regex_extract")
    except ValueError:
        return ToolResult.failure(
            messages.param_block("regex_extract", "text", "字符串", type(text).__name__, "订单 A123"),
            "invalid_args",
        )

    try:
        compiled = re.compile(pattern)
    except re.error as exc:
        return ToolResult.failure(
            messages.param_block(
                "regex_extract",
                "pattern",
                f"合法的 Python 正则；编译失败：{exc}",
                pattern,
                r"\d+",
            ),
            "invalid_args",
        )

    matches = list(compiled.finditer(value))
    if not matches:
        return ToolResult.failure(
            messages.empty_block(
                "正则提取",
                f"文本中没有匹配 {pattern!r} 的内容",
                reasons=["可能是模式写错，或文本确实不含该结构"],
                next_steps=["检查是否需要转义特殊字符", "先用更宽泛的模式测试"],
            ),
            "empty",
        )

    shown = matches[:limit]
    lines = []
    for index, match in enumerate(shown, start=1):
        groups = " | ".join(g if g is not None else "" for g in match.groups())
        suffix = f"；分组：{messages.clip(groups, 80)}" if match.groups() else ""
        lines.append(
            f"{index}. `{messages.clip(match.group(0), 80)}`（位置 {match.start()}-{match.end()}{suffix}）"
        )
    if len(matches) > len(shown):
        lines.append(f"……其余 {len(matches) - len(shown)} 处未展示。")

    content = messages.ok_block(
        "正则提取",
        f"匹配到 {len(matches)} 处，展示 {len(shown)} 处",
        lines=lines,
        note="已截断文本到前 20000 个字符。" if truncated else None,
    )
    return ToolResult.success(
        content,
        data={
            "pattern": pattern,
            "total": len(matches),
            "matches": [
                {"text": m.group(0), "start": m.start(), "end": m.end(), "groups": list(m.groups())}
                for m in shown
            ],
            "truncated": truncated,
        },
    )


TEXT_STATS_SPEC = ToolSpec(
    name="text_stats",
    description="统计文本的字符数、行数、英文单词数、汉字数、数字字符数和标点数。",
    parameters=make_object_schema(
        {"text": {"type": "string", "description": "要统计的文本"}},
        ["text"],
    ),
    handler=text_stats,
    cli_name="text",
    cli_help="文本统计",
    tags=("text", "local"),
)

REGEX_EXTRACT_SPEC = ToolSpec(
    name="regex_extract",
    description="用 Python 正则表达式从文本中提取匹配项，返回匹配文本、位置和分组。",
    parameters=make_object_schema(
        {
            "text": {"type": "string", "description": "要搜索的文本"},
            "pattern": {"type": "string", "description": "Python 正则表达式，例如 \\d+"},
            "limit": {
                "type": "integer",
                "description": "最多展示多少条，1-50，默认 20",
                "default": 20,
                "minimum": 1,
                "maximum": 50,
            },
        },
        ["text", "pattern"],
    ),
    handler=regex_extract,
    cli_name="regex",
    cli_help="正则提取",
    tags=("text", "local"),
)
