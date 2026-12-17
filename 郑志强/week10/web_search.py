"""
联网搜索工具：web_search
返回 {ok, content, error_type, latency_ms, data}，与 registry.dispatch 契约一致。
环境变量：
  SEARCH_PROVIDER=ddg|tavily|serper|bocha   默认 ddg
  TAVILY_API_KEY / SERPER_API_KEY / BOCHA_API_KEY
  WEB_SEARCH_TIMEOUT=15
  WEB_FETCH_TIMEOUT=10
  WEB_ENABLE_FETCH=1       0 则只返回摘要不抓正文
"""
from __future__ import annotations
import os
import re
import time
from datetime import datetime

import requests
from bs4 import BeautifulSoup

DEFAULT_TOP_K = 5
MAX_TOP_K = 10
DEFAULT_FETCH_TOP_K = 2
MAX_FETCH_TOP_K = 5
DEFAULT_MAX_CHARS = 4000
MAX_CHARS_LIMIT = 12000
UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/122.0 Safari/537.36")


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except Exception:
        return default


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def _provider() -> str:
    return os.getenv("SEARCH_PROVIDER", "ddg").strip().lower()


def _search_ddg(query: str, top_k: int, site: str = ""):
    try:
        from ddgs import DDGS  # 新版包名
    except ImportError:
        from duckduckgo_search import DDGS  # 旧版包名
    q = f"{query} site:{site}" if site else query
    out = []
    with DDGS() as ddgs:
        for r in ddgs.text(q, max_results=top_k):
            out.append({
                "title": r.get("title", ""),
                "url": r.get("href") or r.get("url", ""),
                "snippet": r.get("body", ""),
                "published": r.get("published", ""),
                "source": "duckduckgo",
            })
    return out[:top_k]


def _search_tavily(query: str, top_k: int, site: str = ""):
    key = os.getenv("TAVILY_API_KEY")
    if not key:
        raise RuntimeError("未配置 TAVILY_API_KEY")
    q = f"{query} site:{site}" if site else query
    resp = requests.post(
        "https://api.tavily.com/search",
        json={"api_key": key, "query": q, "max_results": top_k},
        timeout=_env_int("WEB_SEARCH_TIMEOUT", 15),
    )
    resp.raise_for_status()
    data = resp.json()
    return [{
        "title": r.get("title", ""),
        "url": r.get("url", ""),
        "snippet": r.get("content", ""),
        "published": r.get("published_date", ""),
        "source": "tavily",
    } for r in data.get("results", [])][:top_k]


def _search_serper(query: str, top_k: int, site: str = ""):
    key = os.getenv("SERPER_API_KEY")
    if not key:
        raise RuntimeError("未配置 SERPER_API_KEY")
    q = f"{query} site:{site}" if site else query
    resp = requests.post(
        "https://google.serper.dev/search",
        headers={"X-API-KEY": key, "Content-Type": "application/json"},
        json={"q": q, "num": top_k},
        timeout=_env_int("WEB_SEARCH_TIMEOUT", 15),
    )
    resp.raise_for_status()
    data = resp.json()
    return [{
        "title": r.get("title", ""),
        "url": r.get("link", ""),
        "snippet": r.get("snippet", ""),
        "published": r.get("date", ""),
        "source": "serper",
    } for r in data.get("organic", [])][:top_k]


def _search_bocha(query: str, top_k: int, site: str = ""):
    key = os.getenv("BOCHA_API_KEY")
    if not key:
        raise RuntimeError("未配置 BOCHA_API_KEY")
    q = f"{query} site:{site}" if site else query
    resp = requests.post(
        "https://api.bochaai.com/v1/web-search",
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        json={"query": q, "count": top_k, "summary": True},
        timeout=_env_int("WEB_SEARCH_TIMEOUT", 15),
    )
    resp.raise_for_status()
    data = resp.json()
    pages = data.get("data", {}).get("webPages", {}).get("value", [])
    return [{
        "title": r.get("name", ""),
        "url": r.get("url", ""),
        "snippet": r.get("summary") or r.get("snippet", ""),
        "published": r.get("datePublished", ""),
        "source": "bocha",
    } for r in pages][:top_k]


def _fetch_page(url: str, max_chars: int) -> dict:
    if not url or not url.startswith(("http://", "https://")):
        return {"ok": False, "text": "", "title": "", "error": "非法 URL"}
    try:
        resp = requests.get(url, headers={"User-Agent": UA},
                            timeout=_env_int("WEB_FETCH_TIMEOUT", 10))
        resp.raise_for_status()
        if not resp.encoding or resp.encoding.lower() == "iso-8859-1":
            resp.encoding = resp.apparent_encoding or "utf-8"
        soup = BeautifulSoup(resp.text, "html.parser")
        for tag in soup(["script", "style", "noscript", "svg", "nav",
                         "footer", "header", "aside", "form"]):
            tag.decompose()
        title = _clean(soup.title.get_text() if soup.title else "")
        body = soup.find("article") or soup.find("main") or soup.body or soup
        text = _clean(body.get_text(" ", strip=True))
        if len(text) > max_chars:
            text = text[:max_chars] + "…（已截断）"
        return {"ok": True, "text": text, "title": title, "error": ""}
    except Exception as e:
        return {"ok": False, "text": "", "title": "", "error": f"{type(e).__name__}: {e}"}


def web_search(query: str, top_k: int = 5, fetch_top_k: int = 2,
               max_chars: int = 4000, site: str = "") -> dict:
    t0 = time.perf_counter()
    try:
        query = (query or "").strip()
        if not query:
            return {"ok": False, "content": "query 不能为空", "error_type": "invalid_args",
                    "latency_ms": 0, "data": None}

        top_k = max(1, min(int(top_k or DEFAULT_TOP_K), MAX_TOP_K))
        fetch_top_k = max(0, min(int(fetch_top_k if fetch_top_k is not None else DEFAULT_FETCH_TOP_K),
                                 MAX_FETCH_TOP_K))
        max_chars = max(500, min(int(max_chars or DEFAULT_MAX_CHARS), MAX_CHARS_LIMIT))
        site = (site or "").strip()

        provider = _provider()
        if provider == "tavily":
            results = _search_tavily(query, top_k, site)
        elif provider == "serper":
            results = _search_serper(query, top_k, site)
        elif provider == "bocha":
            results = _search_bocha(query, top_k, site)
        else:
            results = _search_ddg(query, top_k, site)

        if not results:
            return {"ok": False, "content": f"联网搜索无结果：{query}", "error_type": "empty_result",
                    "latency_ms": int((time.perf_counter() - t0) * 1000),
                    "data": {"results": []}}

        enable_fetch = os.getenv("WEB_ENABLE_FETCH", "1").strip().lower() not in {"0", "false", "no", "off"}
        for i, r in enumerate(results):
            r["fetched"] = False
            r["fetch_error"] = ""
            r["text"] = r.get("snippet", "")
            if enable_fetch and i < fetch_top_k:
                fr = _fetch_page(r.get("url", ""), max_chars)
                if fr["ok"] and fr["text"]:
                    r["text"] = fr["text"]
                    r["fetched"] = True
                    if fr.get("title") and not r.get("title"):
                        r["title"] = fr["title"]
                else:
                    r["fetch_error"] = fr["error"]

        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        lines = [f"联网搜索：{query}（provider={provider}，抓取时间={now}，共{len(results)}条）"]
        for i, r in enumerate(results, 1):
            lines.append(f"\n[{i}] {r.get('title') or '（无标题）'}")
            lines.append(f"URL: {r.get('url', '')}")
            if r.get("published"):
                lines.append(f"发布时间: {r['published']}")
            if r.get("fetched"):
                lines.append(f"正文摘录（已抓取）: {r['text']}")
            else:
                lines.append(f"摘要: {r['text']}")
                if r.get("fetch_error"):
                    lines.append(f"（正文抓取失败：{r['fetch_error']}，仅用摘要）")

        return {"ok": True, "content": "\n".join(lines), "error_type": None,
                "latency_ms": int((time.perf_counter() - t0) * 1000),
                "data": {"provider": provider, "query": query, "results": results}}
    except Exception as e:
        return {"ok": False, "content": f"联网搜索失败：{type(e).__name__}: {e}",
                "error_type": "network_error",
                "latency_ms": int((time.perf_counter() - t0) * 1000), "data": None}
    
WEB_SEARCH_SPEC = {
    "type": "function",
    "function": {
        "name": "web_search",
        "description": (
            "联网搜索并抓取网页正文，返回标题、URL、发布时间、摘要/正文摘录。"
            "用于实时新闻、政策、行业动态、未收录公司等外部信息。"
            "\n不要用于："
            "① 已下载年报里的财务数字、指标、原文 → 用 search_report；"
            "② 控股链、关联交易、名单聚合、时序/否证 → 用 query_graph。"
            "\n回答必须写来源 URL 与抓取时间；搜不到或抓取失败要如实说，不要凭记忆补全。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "搜索关键词或短句"},
                "top_k": {"type": "integer", "description": "返回条数，默认 5，最多 10"},
                "fetch_top_k": {"type": "integer", "description": "抓前几条正文，默认 2，最多 5；0 只摘要"},
                "max_chars": {"type": "integer", "description": "单页正文最大字符，默认 4000"},
                "site": {"type": "string", "description": "限定域名，如 gov.cn / eastmoney.com"},
            },
            "required": ["query"],
        },
    },
}