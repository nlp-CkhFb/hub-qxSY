"""Eastmoney news search (JSONP endpoint, no key required)."""

from __future__ import annotations

import html
import json
import re
from datetime import datetime

from common.types import ToolResult
from . import http_utils, messages
from .base import ToolSpec, make_object_schema

_URL = "https://search-api-web.eastmoney.com/search/jsonp"
_HEADERS = {
    "Referer": "https://so.eastmoney.com/",
    "Accept": "*/*",
}

_TAG_RE = re.compile(r"<[^>]+>")


def _clean(text: str) -> str:
    return html.unescape(_TAG_RE.sub("", text or "")).strip()


def _parse_jsonp(text: str) -> dict:
    start = text.find("(")
    end = text.rfind(")")
    if start < 0 or end <= start:
        raise ValueError("返回内容不是 JSONP")
    return json.loads(text[start + 1 : end])


def search_news(keyword: str, limit: int = 5) -> ToolResult:
    """Search recent financial news by keyword."""
    if not isinstance(keyword, str) or not keyword.strip():
        return ToolResult.failure(
            messages.param_block("search_news", "keyword", "非空关键词", keyword, "茅台"),
            "invalid_args",
        )
    keyword = keyword.strip()
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 10:
        return ToolResult.failure(
            messages.param_block("search_news", "limit", "1 到 10 之间的整数", limit, "5"),
            "invalid_args",
        )

    payload = {
        "uid": "",
        "keyword": keyword,
        "type": ["cmsArticleWebOld"],
        "client": "web",
        "clientType": "web",
        "clientVersion": "curr",
        "param": {
            "cmsArticleWebOld": {
                "searchScope": "default",
                "sort": "default",
                "pageIndex": 1,
                "pageSize": limit,
                "preTag": "<em>",
                "postTag": "</em>",
            }
        },
    }
    result = http_utils.request(
        _URL,
        params={"cb": "callback", "param": json.dumps(payload, ensure_ascii=False)},
        headers=_HEADERS,
        as_json=False,
        timeout=10.0,
    )
    if not result.ok:
        error_type = result.error_type or "exec_error"
        if error_type == "empty":
            return ToolResult.failure(
                messages.empty_block("新闻搜索", f"没有搜到“{keyword}”的新闻", reasons=["关键词可能太窄"], next_steps=["换一个更宽泛的关键词"]),
                "empty",
            )
        return ToolResult.failure(
            messages.fail_block("新闻搜索", f"东方财富接口失败：{result.error}", next_steps=["稍后重试", "换一个关键词"]),
            error_type,
        )

    try:
        data = _parse_jsonp(str(result.data))
        articles = data["result"]["cmsArticleWebOld"]
    except (ValueError, KeyError, TypeError):
        return ToolResult.failure(
            messages.fail_block("新闻搜索", "接口返回结构无法解析", next_steps=["稍后重试"]),
            "exec_error",
        )

    if not articles:
        return ToolResult.failure(
            messages.empty_block("新闻搜索", f"没有搜到“{keyword}”的新闻", reasons=["暂时没有相关报道"], next_steps=["换一个关键词"]),
            "empty",
        )

    lines = []
    for index, article in enumerate(articles[:limit], start=1):
        title = _clean(article.get("title", ""))
        source = _clean(article.get("mediaName", "")) or "东方财富"
        date = _clean(article.get("date", ""))
        summary = _clean(article.get("content", ""))
        suffix = f"（{source}，{date}）" if date else f"（{source}）"
        lines.append(f"{index}. {messages.clip(title, 80)}{suffix}")
        if summary:
            lines.append(f"   {messages.clip(summary, 110)}")

    content = messages.ok_block(
        "新闻搜索",
        f"“{keyword}” 找到 {len(articles)} 条相关新闻",
        lines=lines,
        source="东方财富",
        as_of=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        note="标题和摘要来自公开搜索结果；点链接可看原文。",
    )
    return ToolResult.success(
        content,
        data={
            "keyword": keyword,
            "count": len(articles),
            "articles": [
                {
                    "title": _clean(a.get("title", "")),
                    "url": a.get("url", ""),
                    "source": _clean(a.get("mediaName", "")) or "东方财富",
                    "date": _clean(a.get("date", "")),
                }
                for a in articles[:limit]
            ],
        },
    )


SPEC = ToolSpec(
    name="search_news",
    description="按关键词搜索近期财经/公司新闻，返回标题、来源、日期和摘要。",
    parameters=make_object_schema(
        {
            "keyword": {"type": "string", "description": "搜索关键词，例如 茅台、比亚迪、降息"},
            "limit": {
                "type": "integer",
                "description": "返回条数，1-10，默认 5",
                "default": 5,
                "minimum": 1,
                "maximum": 10,
            },
        },
        ["keyword"],
    ),
    handler=search_news,
    cli_name="news",
    cli_help="搜索财经新闻",
    network=True,
    tags=("news", "network"),
)
