"""Fetch web pages and turn them into readable text for retrieval.

A search snippet is always kept as a fallback: if a site blocks the bot or
returns JavaScript-only HTML, the RAG pipeline can still use the snippet as
limited evidence, and the trace says so (``from_snippet=True``).
"""

from __future__ import annotations

import ipaddress
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from typing import Any
from urllib.parse import urlparse

import requests
from bs4 import BeautifulSoup

from .web_search import USER_AGENT

ALLOWED_CONTENT_TYPES = ("text/html", "application/xhtml+xml", "text/plain")
DROP_TAGS = (
    "script",
    "style",
    "noscript",
    "svg",
    "canvas",
    "iframe",
    "form",
    "nav",
    "footer",
    "header",
    "aside",
)
BOILERPLATE = (
    "登录",
    "注册",
    "扫码",
    "分享到",
    "分享至",
    "责任编辑",
    "免责声明",
    "版权所有",
    "copyright",
    "icp备",
    "关注我们",
    "打开app",
    "阅读原文",
    "返回首页",
    "网站地图",
    "相关阅读",
    "热门推荐",
    "点击查看",
)
_CANDIDATE_SELECTORS = (
    "article",
    "main",
    "[role=main]",
    ".article-content",
    ".article_content",
    ".article-body",
    ".post-content",
    ".entry-content",
    ".content",
    "#content",
    "#artibody",
)
_DATE_KEYS = (
    "article:published_time",
    "og:published_time",
    "datePublished",
    "publishdate",
    "pubdate",
    "date",
)


@dataclass
class Page:
    url: str
    final_url: str = ""
    title: str = ""
    site: str = ""
    published: str = ""
    text: str = ""
    chars: int = 0
    ok: bool = False
    from_snippet: bool = False
    error_type: str = ""
    error: str = ""
    elapsed_ms: int = 0
    source: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _is_public_http_url(url: str) -> bool:
    parsed = urlparse(url or "")
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        return False
    host = parsed.hostname.lower()
    if host in {"localhost", "localhost.localdomain"} or host.endswith((".local", ".internal")):
        return False
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return True
    return not (
        address.is_private
        or address.is_loopback
        or address.is_link_local
        or address.is_reserved
        or address.is_multicast
        or address.is_unspecified
    )


def _decode(raw: bytes, content_type: str) -> str:
    encodings: list[str] = []
    match = re.search(r"charset=([\w-]+)", content_type or "", re.IGNORECASE)
    if match:
        encodings.append(match.group(1))
    head = raw[:4096]
    match = re.search(rb"<meta[^>]+charset=[\"']?([\w-]+)", head, re.IGNORECASE)
    if match:
        encodings.append(match.group(1).decode("ascii", "ignore"))
    match = re.search(
        rb"<meta[^>]+content=[\"'][^\"']*charset=([\w-]+)", head, re.IGNORECASE
    )
    if match:
        encodings.append(match.group(1).decode("ascii", "ignore"))
    encodings.extend(["utf-8", "gb18030"])
    seen: set[str] = set()
    for encoding in encodings:
        key = encoding.lower()
        if key in seen:
            continue
        seen.add(key)
        try:
            return raw.decode(encoding)
        except (LookupError, UnicodeDecodeError):
            continue
    return raw.decode("utf-8", errors="replace")


def _clean_line(line: str) -> str:
    return re.sub(r"[ \t\u00a0\u3000]+", " ", line).strip()


def _extract_date(soup: BeautifulSoup) -> str:
    for key in _DATE_KEYS:
        for attrs in ({"property": key}, {"name": key}, {"itemprop": key}):
            node = soup.find("meta", attrs=attrs)
            if node and node.get("content"):
                value = _clean_line(node["content"])
                if value:
                    return value[:40]
    node = soup.find("time")
    if node:
        value = _clean_line(node.get("datetime") or node.get_text(" ", strip=True))
        if value:
            return value[:40]
    return ""


def extract_readable(html_text: str, url: str = "") -> dict[str, Any]:
    """Extract title, date, and readable body text from one HTML document."""
    soup = BeautifulSoup(html_text, "html.parser")
    title = ""
    og_title = soup.find("meta", attrs={"property": "og:title"})
    if og_title and og_title.get("content"):
        title = _clean_line(og_title["content"])
    if not title and soup.title:
        title = _clean_line(soup.title.get_text(" ", strip=True))
    published = _extract_date(soup)

    for tag in soup(DROP_TAGS):
        tag.decompose()
    for tag in soup.select(
        ".ad, .ads, .advert, .sidebar, .comment, .comments, .related, .recommend, .share, "
        ".toolbar, .breadcrumb, .pagination, .footer, .header, .nav"
    ):
        tag.decompose()

    node = None
    for selector in _CANDIDATE_SELECTORS:
        candidates = []
        for candidate in soup.select(selector):
            size = len(candidate.get_text(" ", strip=True))
            if size > 200:
                candidates.append((size, candidate))
        if candidates:
            node = max(candidates, key=lambda pair: pair[0])[1]
            break
    if node is None:
        node = soup.body or soup

    raw_text = node.get_text("\n")
    lines: list[str] = []
    previous = ""
    for raw_line in raw_text.splitlines():
        line = _clean_line(raw_line)
        if len(line) < 2 or line == previous:
            continue
        lowered = line.lower()
        if any(pattern in lowered for pattern in BOILERPLATE) and len(line) < 40:
            continue
        lines.append(line)
        previous = line
    text = "\n".join(lines).strip()
    site = urlparse(url).netloc.lower()
    if site.startswith("www."):
        site = site[4:]
    return {"title": title, "published": published, "text": text, "site": site}


def fetch_page(
    url: str,
    *,
    title: str = "",
    timeout: float = 12.0,
    max_chars: int = 12000,
    max_bytes: int = 1_500_000,
) -> Page:
    started = time.perf_counter()
    page = Page(url=url, final_url=url, title=title)
    if not _is_public_http_url(url):
        page.error_type = "blocked_url"
        page.error = "只允许抓取公网 http/https 页面"
        page.elapsed_ms = int((time.perf_counter() - started) * 1000)
        return page
    try:
        response = requests.get(
            url,
            headers={
                "User-Agent": USER_AGENT,
                "Accept": "text/html,application/xhtml+xml,text/plain;q=0.9,*/*;q=0.5",
                "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.6",
            },
            timeout=timeout,
            stream=True,
            allow_redirects=True,
        )
        with response:
            page.final_url = response.url
            if not _is_public_http_url(response.url):
                page.error_type = "blocked_url"
                page.error = "重定向到了非公网地址"
                return page
            status = response.status_code
            if status >= 400:
                page.error_type = f"http_{status}"
                page.error = f"HTTP {status}"
                return page
            content_type = (response.headers.get("Content-Type") or "").lower()
            base_type = content_type.split(";")[0].strip()
            if base_type and base_type not in ALLOWED_CONTENT_TYPES:
                page.error_type = "unsupported_type"
                page.error = f"不支持的内容类型：{base_type}"
                return page

            chunks: list[bytes] = []
            total = 0
            for chunk in response.iter_content(chunk_size=65536):
                if not chunk:
                    continue
                chunks.append(chunk)
                total += len(chunk)
                if total > max_bytes:
                    page.error_type = "too_large"
                    page.error = f"页面超过 {max_bytes} 字节上限"
                    return page
            raw = b"".join(chunks)
            if not raw:
                page.error_type = "empty"
                page.error = "页面内容为空"
                return page

            if base_type == "text/plain":
                text = _decode(raw, content_type)
                page.title = title or (text.splitlines()[0][:80] if text.strip() else "")
                page.published = ""
                page.site = urlparse(url).netloc.lower().removeprefix("www.")
            else:
                html_text = _decode(raw, content_type)
                extracted = extract_readable(html_text, response.url)
                page.title = extracted["title"] or title
                page.published = extracted["published"]
                page.site = extracted["site"]
                text = extracted["text"]

            text = text.strip()
            if len(text) < 80:
                page.error_type = "empty"
                page.error = f"正文过短（{len(text)} 字符）"
                page.text = text
                page.chars = len(text)
                return page
            if len(text) > max_chars:
                cut = text.rfind("\n", 0, max_chars)
                text = text[: cut if cut > max_chars // 2 else max_chars].rstrip()
            page.text = text
            page.chars = len(text)
            page.ok = True
            return page
    except requests.Timeout:
        page.error_type = "timeout"
        page.error = "抓取超时"
    except requests.RequestException as exc:
        page.error_type = "network"
        page.error = f"抓取失败：{type(exc).__name__}: {exc}"
    except Exception as exc:  # parsing / unexpected errors should not kill the batch
        page.error_type = "exec_error"
        page.error = f"抓取异常：{type(exc).__name__}: {exc}"
    finally:
        page.elapsed_ms = int((time.perf_counter() - started) * 1000)
    return page


def _fallback_page(result: dict[str, Any], reason: str = "") -> Page:
    snippet = (result.get("snippet") or "").strip()
    title = (result.get("title") or "").strip()
    site = urlparse(result.get("url", "")).netloc.lower().removeprefix("www.")
    page = Page(
        url=result.get("url", ""),
        final_url=result.get("url", ""),
        title=title,
        site=site,
        published=result.get("published", ""),
        text=snippet,
        chars=len(snippet),
        ok=False,
        from_snippet=bool(snippet),
        error_type="snippet_only",
        error=reason or "抓取失败，使用搜索摘要",
        source=result.get("source", ""),
        elapsed_ms=0,
    )
    return page


def _fetch_one(
    result: dict[str, Any],
    timeout: float,
    max_chars: int,
    fallback_to_snippet: bool,
) -> dict[str, Any]:
    page = fetch_page(
        result.get("url", ""),
        title=result.get("title", ""),
        timeout=timeout,
        max_chars=max_chars,
    )
    if page.ok:
        if not page.site:
            page.site = urlparse(page.url).netloc.lower().removeprefix("www.")
        page.source = result.get("source", "")
        return page.to_dict()

    snippet = (result.get("snippet") or "").strip()
    if fallback_to_snippet and len(snippet) >= 20:
        fallback = _fallback_page(result, page.error)
        fallback.published = fallback.published or page.published
        return fallback.to_dict()

    page.source = result.get("source", "")
    return page.to_dict()


def fetch_pages(
    results: list[dict[str, Any]],
    limit: int = 5,
    *,
    timeout: float = 12.0,
    max_chars: int = 12000,
    workers: int = 4,
    fallback_to_snippet: bool = True,
) -> list[dict[str, Any]]:
    """Fetch the top results concurrently, preserving search order."""
    selected = results[: max(1, limit)]
    if not selected:
        return []
    pages: dict[int, dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=max(1, min(workers, len(selected)))) as pool:
        futures = {
            pool.submit(_fetch_one, result, timeout, max_chars, fallback_to_snippet): index
            for index, result in enumerate(selected)
        }
        for future in as_completed(futures):
            index = futures[future]
            try:
                pages[index] = future.result()
            except Exception as exc:
                pages[index] = _fallback_page(
                    selected[index], f"抓取线程异常：{type(exc).__name__}: {exc}"
                ).to_dict()
    return [pages[index] for index in range(len(selected))]
