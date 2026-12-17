"""Key-free web search (Bing RSS by default) with a few optional providers.

The training project uses several search backends, so this module keeps a
small provider registry instead of hard-coding one vendor.  Every call returns
a JSON-friendly ``SearchResponse`` so the pipeline can record partial failures
without losing the successful queries.

Providers
---------
bing       Bing RSS (no key), falling back to Bing HTML if RSS is empty.
eastmoney  Eastmoney news search (no key) - useful for finance questions.
tavily     Tavily Search API (needs TAVILY_API_KEY).
auto       Bing first; if it is empty, Eastmoney.
"""

from __future__ import annotations

import base64
import html
import json
import os
import re
import time
from dataclasses import asdict, dataclass, field
from typing import Any
from urllib.parse import parse_qs, urlencode, urlparse, urlunparse, urljoin
from xml.etree import ElementTree as ET

import requests
from bs4 import BeautifulSoup

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
)
DEFAULT_PROVIDER = "bing"
_TRACKING_PARAMS = {
    "utm_source",
    "utm_medium",
    "utm_campaign",
    "utm_term",
    "utm_content",
    "gclid",
    "fbclid",
    "msclkid",
    "spm",
}
_TAG_RE = re.compile(r"<[^>]+>")


@dataclass
class SearchResult:
    title: str
    url: str
    snippet: str = ""
    source: str = "bing"
    published: str = ""
    rank: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SearchResponse:
    ok: bool
    provider: str
    query: str
    results: list[dict[str, Any]] = field(default_factory=list)
    error_type: str = ""
    error: str = ""
    elapsed_ms: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "provider": self.provider,
            "query": self.query,
            "results": self.results,
            "error_type": self.error_type,
            "error": self.error,
            "elapsed_ms": self.elapsed_ms,
        }


def _clean_inline(text: str) -> str:
    text = html.unescape(_TAG_RE.sub(" ", text or ""))
    return re.sub(r"\s+", " ", text).strip()


def normalize_result_url(url: str) -> str:
    """Unwrap Bing redirects, drop fragments/tracking params, keep the host."""
    url = html.unescape((url or "").strip())
    if not url:
        return ""
    if url.startswith("//"):
        url = "https:" + url

    for _ in range(3):
        parsed = urlparse(url)
        if parsed.scheme in {"http", "https"} and parsed.netloc.endswith("bing.com"):
            if parsed.path.startswith("/ck/a"):
                values = parse_qs(parsed.query).get("u", [""])
                if values:
                    value = values[0]
                    if value.startswith("a1"):
                        value = value[2:]
                    value += "=" * (-len(value) % 4)
                    try:
                        decoded = base64.urlsafe_b64decode(value).decode("utf-8")
                    except Exception:
                        decoded = ""
                    if decoded.startswith(("http://", "https://")):
                        url = decoded
                        continue
        break

    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        return ""
    query = [
        (key, value)
        for key, value in parse_qs(parsed.query, keep_blank_values=True).items()
        if key.lower() not in _TRACKING_PARAMS
    ]
    path = parsed.path or "/"
    if path != "/":
        path = path.rstrip("/")
    return urlunparse(
        (parsed.scheme.lower(), parsed.netloc.lower(), path, parsed.params, urlencode(query, doseq=True), "")
    )


def dedupe_key(url: str) -> str:
    """A conservative key: same scheme/host/path, ignoring ``www.`` and query."""
    normalized = normalize_result_url(url)
    if not normalized:
        return ""
    parsed = urlparse(normalized)
    host = parsed.netloc.lower()
    if host.startswith("www."):
        host = host[4:]
    return f"{host}{parsed.path or '/'}"


def _session(session: requests.Session | None) -> requests.Session:
    return session or requests.Session()


def _parse_bing_rss(xml_bytes: bytes, source: str = "bing") -> list[SearchResult]:
    root = ET.fromstring(xml_bytes)
    items: list[SearchResult] = []
    for item in root.iter("item"):
        title = _clean_inline(item.findtext("title") or "")
        link = normalize_result_url(item.findtext("link") or "")
        snippet = _clean_inline(item.findtext("description") or "")
        if not title or not link:
            continue
        items.append(
            SearchResult(
                title=title,
                url=link,
                snippet=snippet,
                source=source,
                rank=len(items) + 1,
            )
        )
    return items


def _bing_rss(query: str, limit: int, timeout: float, session: requests.Session) -> list[SearchResult]:
    response = session.get(
        "https://www.bing.com/search",
        params={
            "q": query,
            "format": "rss",
            "count": str(max(limit * 2, 10)),
            "setlang": "zh-Hans",
            "mkt": "zh-CN",
        },
        headers={"User-Agent": USER_AGENT, "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.6"},
        timeout=timeout,
    )
    response.raise_for_status()
    results = _parse_bing_rss(response.content)
    # Bing RSS occasionally repeats the query in the title; keep it as-is.
    return results[:limit]


def _parse_bing_html(html_text: str, limit: int) -> list[SearchResult]:
    soup = BeautifulSoup(html_text, "html.parser")
    results: list[SearchResult] = []
    for node in soup.select("li.b_algo"):
        anchor = node.select_one("h2 a")
        if anchor is None:
            continue
        title = _clean_inline(anchor.get_text(" ", strip=True))
        url = normalize_result_url(anchor.get("href", ""))
        snippet_node = node.select_one(".b_caption p") or node.select_one("p")
        snippet = _clean_inline(snippet_node.get_text(" ", strip=True)) if snippet_node else ""
        if not title or not url:
            continue
        results.append(
            SearchResult(
                title=title,
                url=url,
                snippet=snippet,
                source="bing",
                rank=len(results) + 1,
            )
        )
        if len(results) >= limit:
            break
    return results


def _bing_html(query: str, limit: int, timeout: float, session: requests.Session) -> list[SearchResult]:
    response = session.get(
        "https://www.bing.com/search",
        params={"q": query, "setlang": "zh-Hans", "mkt": "zh-CN"},
        headers={"User-Agent": USER_AGENT, "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.6"},
        timeout=timeout,
    )
    response.raise_for_status()
    return _parse_bing_html(response.text, limit)


def _bing_search(query: str, limit: int, timeout: float, session: requests.Session) -> list[SearchResult]:
    results: list[SearchResult] = []
    try:
        results = _bing_rss(query, limit, timeout, session)
    except Exception:
        results = []
    if not results:
        results = _bing_html(query, limit, timeout, session)
    return results


def _parse_jsonp(text: str) -> dict[str, Any]:
    start = text.find("(")
    end = text.rfind(")")
    if start < 0 or end <= start:
        raise ValueError("返回内容不是 JSONP")
    return json.loads(text[start + 1 : end])


def _eastmoney_search(query: str, limit: int, timeout: float, session: requests.Session) -> list[SearchResult]:
    payload = {
        "uid": "",
        "keyword": query,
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
    response = session.get(
        "https://search-api-web.eastmoney.com/search/jsonp",
        params={"cb": "callback", "param": json.dumps(payload, ensure_ascii=False)},
        headers={
            "User-Agent": USER_AGENT,
            "Referer": "https://so.eastmoney.com/",
            "Accept": "*/*",
        },
        timeout=timeout,
    )
    response.raise_for_status()
    data = _parse_jsonp(response.text)
    articles = data["result"]["cmsArticleWebOld"]
    results: list[SearchResult] = []
    for article in articles or []:
        title = _clean_inline(article.get("title", ""))
        url = normalize_result_url(article.get("url", ""))
        if not title or not url:
            continue
        results.append(
            SearchResult(
                title=title,
                url=url,
                snippet=_clean_inline(article.get("content", "")),
                source=_clean_inline(article.get("mediaName", "")) or "东方财富",
                published=_clean_inline(article.get("date", "")),
                rank=len(results) + 1,
            )
        )
        if len(results) >= limit:
            break
    return results


def _tavily_search(query: str, limit: int, timeout: float, session: requests.Session) -> list[SearchResult]:
    api_key = os.getenv("TAVILY_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("使用 tavily 需要设置 TAVILY_API_KEY")
    response = session.post(
        "https://api.tavily.com/search",
        json={
            "api_key": api_key,
            "query": query,
            "max_results": limit,
            "search_depth": "basic",
            "include_answer": False,
            "include_raw_content": False,
        },
        timeout=timeout,
    )
    response.raise_for_status()
    data = response.json()
    results: list[SearchResult] = []
    for item in data.get("results", []) or []:
        title = _clean_inline(item.get("title", ""))
        url = normalize_result_url(item.get("url", ""))
        if not title or not url:
            continue
        results.append(
            SearchResult(
                title=title,
                url=url,
                snippet=_clean_inline(item.get("content", "")),
                source="tavily",
                published=_clean_inline(str(item.get("published_date", "") or "")),
                rank=len(results) + 1,
            )
        )
    return results[:limit]


def _auto_search(query: str, limit: int, timeout: float, session: requests.Session) -> list[SearchResult]:
    results = _bing_search(query, limit, timeout, session)
    if not results:
        try:
            results = _eastmoney_search(query, limit, timeout, session)
        except Exception:
            results = []
    return results


_PROVIDERS = {
    "bing": _bing_search,
    "eastmoney": _eastmoney_search,
    "tavily": _tavily_search,
    "auto": _auto_search,
}


def search_web(
    query: str,
    limit: int = 8,
    provider: str | None = None,
    timeout: float = 15.0,
    session: requests.Session | None = None,
) -> dict[str, Any]:
    """Search the live web and always return a JSON-friendly response dict."""
    started = time.perf_counter()
    provider = (provider or os.getenv("SEARCH_PROVIDER") or DEFAULT_PROVIDER).strip().lower()
    query = (query or "").strip()
    if not query:
        return SearchResponse(
            ok=False, provider=provider, query=query, error_type="invalid_args",
            error="查询不能为空", elapsed_ms=0,
        ).to_dict()
    limit = max(1, min(int(limit), 20))
    if provider not in _PROVIDERS:
        return SearchResponse(
            ok=False, provider=provider, query=query, error_type="invalid_args",
            error=f"未知搜索提供方：{provider}",
            elapsed_ms=int((time.perf_counter() - started) * 1000),
        ).to_dict()

    close_session = session is None
    http = _session(session)
    last_error = ""
    try:
        for attempt in range(2):
            try:
                results = _PROVIDERS[provider](query, limit, timeout, http)
                rows = []
                for index, item in enumerate(results[:limit], start=1):
                    row = item.to_dict()
                    row["rank"] = index
                    rows.append(row)
                return SearchResponse(
                    ok=True,
                    provider=provider,
                    query=query,
                    results=rows,
                    error_type="" if rows else "empty",
                    elapsed_ms=int((time.perf_counter() - started) * 1000),
                ).to_dict()
            except requests.Timeout as exc:
                last_error = f"搜索超时：{exc}"
            except requests.RequestException as exc:
                last_error = f"搜索网络错误：{exc}"
            except Exception as exc:  # parse / API shape error
                last_error = f"搜索失败：{type(exc).__name__}: {exc}"
            if attempt == 0:
                time.sleep(0.8)
        return SearchResponse(
            ok=False,
            provider=provider,
            query=query,
            error_type="search_error",
            error=last_error,
            elapsed_ms=int((time.perf_counter() - started) * 1000),
        ).to_dict()
    finally:
        if close_session:
            http.close()


def provider_names() -> list[str]:
    return sorted(_PROVIDERS)
