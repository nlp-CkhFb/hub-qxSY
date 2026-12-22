"""Tavily 联网搜索工具。"""

import os
import time
from typing import Any

import requests


TAVILY_SEARCH_URL = "https://api.tavily.com/search"


def search(query: str, max_results: int = 5, search_depth: str = "basic") -> dict:
    """调用 Tavily Search API，返回给 Agent 的结构化结果。"""
    started = time.perf_counter()

    query = (query or "").strip()
    if not query:
        elapsed = int((time.perf_counter() - started) * 1000)
        return {
            "ok": False,
            "content": "【联网搜索·参数错误】query 不能为空。下一步：提供具体搜索关键词后重试。",
            "error_type": "exec_error",
            "latency_ms": elapsed,
            "data": None,
        }

    if not isinstance(max_results, int) or isinstance(max_results, bool):
        max_results = 5
    max_results = max(1, min(max_results, 10))

    if search_depth not in {"basic", "advanced"}:
        search_depth = "basic"

    api_key = os.getenv("TAVILY_API_KEY", "").strip()
    if not api_key:
        elapsed = int((time.perf_counter() - started) * 1000)
        return {
            "ok": False,
            "content": (
                "【联网搜索·未配置】未配置 TAVILY_API_KEY。"
                "下一步：设置环境变量后重试；不要用记忆替代实时检索。"
            ),
            "error_type": "exec_error",
            "latency_ms": elapsed,
            "data": None,
        }

    payload = {
        "api_key": api_key,
        "query": query,
        "search_depth": search_depth,
        "max_results": max_results,
        "include_answer": True,
        "include_raw_content": False,
    }

    try:
        response = requests.post(TAVILY_SEARCH_URL, json=payload, timeout=30)
    except requests.Timeout:
        elapsed = int((time.perf_counter() - started) * 1000)
        return {
            "ok": False,
            "content": "【联网搜索·超时】Tavily 30 秒内未响应。下一步：换更短的关键词或稍后重试。",
            "error_type": "timeout",
            "latency_ms": elapsed,
            "data": None,
        }
    except requests.RequestException as exc:
        elapsed = int((time.perf_counter() - started) * 1000)
        return {
            "ok": False,
            "content": f"【联网搜索·调用失败】网络请求异常：{type(exc).__name__}。下一步：检查网络或稍后重试。",
            "error_type": "exec_error",
            "latency_ms": elapsed,
            "data": None,
        }

    elapsed = int((time.perf_counter() - started) * 1000)
    if response.status_code == 401:
        return {
            "ok": False,
            "content": "【联网搜索·鉴权失败】TAVILY_API_KEY 无效或已过期。下一步：检查密钥后重试，不要重复发相同请求。",
            "error_type": "exec_error",
            "latency_ms": elapsed,
            "data": None,
        }
    if response.status_code == 429:
        return {
            "ok": False,
            "content": "【联网搜索·限流】Tavily 请求频率或配额已达上限。下一步：停止重试，改用已有资料回答或稍后再试。",
            "error_type": "timeout",
            "latency_ms": elapsed,
            "data": None,
        }
    if not response.ok:
        return {
            "ok": False,
            "content": f"【联网搜索·调用失败】Tavily 返回 HTTP {response.status_code}。下一步：稍后重试或检查服务状态。",
            "error_type": "exec_error",
            "latency_ms": elapsed,
            "data": None,
        }

    try:
        payload: dict[str, Any] = response.json()
    except ValueError:
        return {
            "ok": False,
            "content": "【联网搜索·异常响应】Tavily 返回的不是合法 JSON。下一步：稍后重试，不要据此编造结果。",
            "error_type": "exec_error",
            "latency_ms": elapsed,
            "data": None,
        }

    results = payload.get("results") or []
    if not results:
        return {
            "ok": False,
            "content": (
                f"【联网搜索·暂无结果】没有找到与「{query}」相关的网页。"
                "下一步：换更具体或更简单的关键词；查不到就是查不到，不要用记忆补充。"
            ),
            "error_type": "empty",
            "latency_ms": elapsed,
            "data": {"query": query, "answer": payload.get("answer"), "results": []},
        }

    lines: list[str] = [f"【联网搜索】已找到与「{query}」相关的网页结果："]
    answer = (payload.get("answer") or "").strip()
    if answer:
        lines.append(f"概要：{answer}")

    data_results: list[dict[str, Any]] = []
    for index, item in enumerate(results[:max_results], start=1):
        title = str(item.get("title") or "无标题").strip()
        url = str(item.get("url") or "").strip()
        snippet = str(item.get("content") or "无摘要").strip()
        published = str(item.get("published_date") or "未知时间").strip()
        lines.append(f"{index}. {title}\n   摘要：{snippet}\n   来源：{url}\n   时间：{published}")
        data_results.append({
            "title": title,
            "url": url,
            "snippet": snippet,
            "published_date": item.get("published_date"),
            "score": item.get("score"),
        })

    lines.append("来源：Tavily 实时网页搜索。引用结论时注明网页来源与时间。")
    return {
        "ok": True,
        "content": "\n".join(lines),
        "error_type": None,
        "latency_ms": elapsed,
        "data": {"query": query, "answer": payload.get("answer"), "results": data_results},
    }
