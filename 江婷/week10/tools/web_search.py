"""
联网搜索工具（第 10 周作业 · 核心能力）。

作业题：「编写一个有联网搜索能力的 agent」。本文件就是那个「联网搜索能力」——
调用 Tavily Search / Extract，把公开网页的检索结果清洗成 LLM 能直接读的片段。

为什么用 Tavily 而不是自己爬搜索页：
  - 返回的是排好序、带 score 的结构化结果，省掉解析 HTML；
  - 每条结果自带 url，回答时能给出处——这是「溯源率」评测的基础；
  - 免费 1000 credits/月、无需信用卡，符合「不花钱」的约束。

两种鉴权（都不写死在代码里，走环境变量）：
  1. 设 TAVILY_API_KEY（tvly- 开头）→ Authorization: Bearer，走账户额度，稳定；
  2. 不设 key → X-Tavily-Access-Mode: keyless，免注册但共享 IP 容易被限流（429）。
  keyless 只用来快速试通，正式演示/评测请配一个免费 key。

失败三态严格分开（这是课上反复强调的）：
  - 429 限流     → exec_error：告诉模型「接口被限流，不是没这条信息」，给换 depth / 稍后重试的下一步；
  - results 为空 → empty：告诉模型「这次没搜到，换个更通用的关键词」，明确这不是故障；
  - 其他网络问题 → fail_block：超时 / 服务错误。
三者都不能让模型自己编一个答案。

返回值沿用 messages 的构造器：工具返回值是给模型看的提示词，不是给人看的日志。
每条摘要裁到 240 字并清掉空白——长文本进上下文会挤爆窗口，且模型读不过来。
"""

import json
import os
import re

from .http_utils import request
from . import messages

TAVILY_SEARCH_URL = "https://api.tavily.com/search"
TAVILY_EXTRACT_URL = "https://api.tavily.com/extract"

MAX_SNIPPET_CHARS = 240


def _auth_headers() -> dict:
    """
    优先用账户 key；没有才退到 keyless。
    两种头互斥，不能同时带——同时带时服务端以 key 为准，keyless 形同虚设。
    """
    key = (os.getenv("TAVILY_API_KEY", "") or "").strip()
    if key:
        return {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    return {"X-Tavily-Access-Mode": "keyless", "Content-Type": "application/json"}


def _has_key() -> bool:
    return bool((os.getenv("TAVILY_API_KEY", "") or "").strip())


def _429_content(tool_cn: str) -> str:
    """限流单独写：它是「接口被限流」，不是「网上没这条信息」，措辞必须分开。"""
    if _has_key():
        next_steps = [
            "稍后再试（免费额度每月 1 号重置，或等限频窗口过去）",
            "把 search_depth 降到 basic（advanced 扣 2 倍额度）",
            "减少 max_results，避免同一秒内连发多次",
        ]
        reason = "Tavily 请求被限流（HTTP 429），账户额度或频率到顶——不代表信息不存在。"
    else:
        next_steps = [
            "注册一个 Tavily 免费 key（每月 1000 次、无需信用卡）写入 TAVILY_API_KEY 后重试",
            "当前用的是免注册 keyless 模式，共享 IP 很容易被限流",
            "稍后再试一次；仍失败就如实告诉用户暂时查不到",
        ]
        reason = "Tavily 免注册模式被限流（HTTP 429，共享 IP）——不代表网上没有这条信息。"
    return messages.fail_block(tool_cn, reason, next_steps)


def _clean_snippet(text: str) -> str:
    snippet = re.sub(r"\s+", " ", text or "").strip()
    if len(snippet) > MAX_SNIPPET_CHARS:
        snippet = snippet[:MAX_SNIPPET_CHARS].rstrip() + "…"
    return snippet


def web_search(query: str, max_results: int = 5, search_depth: str = "basic",
               topic: str = "general", days: int | None = None) -> dict:
    """
    联网搜索。返回标题 + URL + 摘要片段，供模型引用与溯源。

    topic=news 用于时效题（最近 N 天的报道/政策），general 用于通用检索。
    search_depth=basic 扣 1 credit、advanced 扣 2；默认 basic 省额度。
    """
    result = {"ok": False, "content": "", "error_type": None, "latency_ms": 0, "data": None}
    q = (query or "").strip()
    if not q:
        result.update(error_type="exec_error",
                      content=messages.param_block("web_search", "query", "非空搜索问句", query,
                                                   example="query=专病库 数据标准 建设指南"))
        return result

    try:
        limit = max(1, min(int(max_results or 5), 10))
    except (TypeError, ValueError):
        limit = 5
    depth = search_depth if search_depth in {"basic", "advanced"} else "basic"
    topic = topic if topic in {"general", "news"} else "general"

    payload = {
        "query": q, "max_results": limit, "search_depth": depth,
        "topic": topic, "include_answer": False, "include_raw_content": False,
    }
    if topic == "news" and days:
        try:
            payload["days"] = max(1, min(int(days), 365))
        except (TypeError, ValueError):
            pass

    r = request("POST", TAVILY_SEARCH_URL, data=None, headers=_auth_headers(),
                json_body=payload, timeout=15.0, retries=1)
    if not r.ok:
        if "429" in (r.error or ""):
            result.update(error_type="exec_error", latency_ms=r.latency_ms,
                          content=_429_content("联网搜索"))
        else:
            result.update(error_type=r.error_type, latency_ms=r.latency_ms,
                          content=messages.fail_block(
                              "联网搜索", f"Tavily 搜索接口调用失败（{r.error or r.error_type}）。",
                              next_steps=[
                                  "稍后重试一次，不要连续重复调用",
                                  "仍失败就如实告诉用户暂时查不到，不要编造",
                                  "检查 TAVILY_API_KEY 是否有效、额度是否用尽",
                              ]))
        return result

    try:
        payload_resp = json.loads(r.data)
    except (json.JSONDecodeError, TypeError):
        result.update(error_type="exec_error", latency_ms=r.latency_ms,
                      content="Tavily 返回的不是合法 JSON")
        return result

    # 账户额度耗尽时 Tavily 也可能在 200 体里回一个 error 字段，单独拦下来
    if isinstance(payload_resp, dict) and payload_resp.get("error"):
        result.update(error_type="exec_error", latency_ms=r.latency_ms,
                      content=messages.fail_block(
                          "联网搜索", f"Tavily 返回错误：{payload_resp['error']}。",
                          next_steps=["检查 key 与额度", "稍后重试", "不要编造答案"]))
        return result

    items = (payload_resp.get("results") or []) if isinstance(payload_resp, dict) else []
    if not items:
        result.update(error_type="empty", latency_ms=r.latency_ms,
                      content=messages.empty_block(
                          "联网搜索", f"与「{q}」相关的网页结果",
                          reasons=["关键词太窄或用了整句话", "该话题近期没有公开网页"],
                          next_steps=[
                              "换成更短、更通用的关键词（如「专病库 建设规范」而不是整句话）",
                              "时效题可把 topic 设为 news、并给 days 限定范围",
                              "如实告诉用户没有搜到，不要用记忆补充",
                          ]))
        return result

    rows = []
    for it in items[:limit]:
        rows.append({
            "title": re.sub(r"\s+", " ", it.get("title") or "").strip(),
            "url": it.get("url") or "",
            "snippet": _clean_snippet(it.get("content") or ""),
            "score": it.get("score"),
        })

    lines = []
    for i, x in enumerate(rows, 1):
        lines.append(f"{i}. {x['title']}")
        if x["snippet"]:
            lines.append(f"   {x['snippet']}")
        lines.append(f"   链接：{x['url']}")

    result.update(ok=True, data=rows, latency_ms=r.latency_ms,
                  content=messages.ok_block(
                      "联网搜索", f"「{q}」搜到 {len(rows)} 条结果",
                      lines=lines,
                      source="Tavily（公开网页检索）",
                      as_of=messages.now_str(),
                      note=("以上是网页摘要，时效性强且可能有误；回答要引用具体链接、"
                            "必要时用 extract_url 读原文核对。超出资料或需要核验的内容如实说明。"
                            "不要根据标题推断摘要里没写的细节。")))
    return result


def extract_url(urls: list[str], max_chars: int = 1200) -> dict:
    """
    读原文：给定搜索结果里的 url，抽取正文（Tavily Extract）。

    和 web_search 配合成闭环：先搜到链接，再读原文核实——
    这正是「溯源率」评测要考的「答案里的断言能不能在来源里找到」。
    """
    result = {"ok": False, "content": "", "error_type": None, "latency_ms": 0, "data": None}
    clean = [str(u).strip() for u in (urls or []) if str(u).strip().startswith(("http://", "https://"))]
    if not clean:
        result.update(error_type="exec_error",
                      content=messages.param_block("extract_url", "urls", "以 http(s) 开头的链接列表", urls,
                                                   example="urls=[\"https://example.com/guide\"]"))
        return result
    clean = clean[:5]

    try:
        limit_chars = max(200, min(int(max_chars or 1200), 4000))
    except (TypeError, ValueError):
        limit_chars = 1200

    r = request("POST", TAVILY_EXTRACT_URL, headers=_auth_headers(),
                json_body={"urls": clean}, timeout=20.0, retries=1)
    if not r.ok:
        if "429" in (r.error or ""):
            result.update(error_type="exec_error", latency_ms=r.latency_ms,
                          content=_429_content("网页提取"))
        else:
            result.update(error_type=r.error_type, latency_ms=r.latency_ms,
                          content=messages.fail_block(
                              "网页提取", f"Tavily 提取接口失败（{r.error or r.error_type}）。",
                              next_steps=["确认链接来自 web_search 的结果", "稍后重试一次", "不要编造原文内容"]))
        return result

    try:
        payload = json.loads(r.data)
    except (json.JSONDecodeError, TypeError):
        result.update(error_type="exec_error", latency_ms=r.latency_ms,
                      content="Tavily 提取接口返回的不是合法 JSON")
        return result

    items = payload.get("results") or []
    failed = payload.get("failed_results") or []
    if not items:
        result.update(error_type="empty", latency_ms=r.latency_ms,
                      content=messages.empty_block(
                          "网页提取", "这些链接的正文",
                          reasons=["页面需要登录或 JS 渲染", "链接已失效", "站点禁止抓取"],
                          next_steps=[
                              "换搜索结果里的另一条链接重试",
                              "只依据 web_search 拿到的摘要回答，并说明未能读到原文",
                              "不要编造原文里没有的内容",
                          ]))
        return result

    rows = []
    lines = []
    for it in items:
        raw = re.sub(r"\s+", " ", it.get("raw_content") or "").strip()
        body = raw[:limit_chars].rstrip() + ("…" if len(raw) > limit_chars else "")
        rows.append({"url": it.get("url") or "", "text": body})
        lines.append(f"- {it.get('url') or '（无链接）'}")
        lines.append(f"  {body}")
    if failed:
        lines.append(f"（另有 {len(failed)} 条链接未能提取正文）")

    result.update(ok=True, data=rows, latency_ms=r.latency_ms,
                  content=messages.ok_block(
                      "网页提取", f"读到 {len(rows)} 条网页正文",
                      lines=lines, source="Tavily Extract", as_of=messages.now_str(),
                      note="以上是网页正文片段；引用时注明链接，注意时效性与来源可靠性。"))
    return result
