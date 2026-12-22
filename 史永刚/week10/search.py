"""联网搜索：Bing 网页抓取 + 网页正文提取。"""

import base64
import urllib.parse

import requests
from bs4 import BeautifulSoup

UA = ("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
      "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36")
TIMEOUT = 15


def _decode_bing_url(url):
    if "bing.com/ck/a" not in url:
        return url
    qs = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)
    u = qs.get("u", [""])[0]
    if u.startswith("a1"):
        u = u[2:]
    try:
        return base64.urlsafe_b64decode(u + "=" * (-len(u) % 4)).decode("utf-8", "ignore")
    except Exception:
        return url


def bing_search(query, count=5):
    """返回 [{title, url, snippet}]，失败抛异常。"""
    r = requests.get("https://cn.bing.com/search", params={"q": query},
                     headers={"User-Agent": UA}, timeout=TIMEOUT)
    r.raise_for_status()
    soup = BeautifulSoup(r.content, "lxml")
    results = []
    for li in soup.select("li.b_algo"):
        a = li.select_one("h2 a")
        if not a:
            continue
        results.append({
            "title": a.get_text(" ", strip=True),
            "url": _decode_bing_url(a.get("href", "")),
            "snippet": (li.select_one("p").get_text(" ", strip=True)
                        if li.select_one("p") else ""),
        })
        if len(results) >= count:
            break
    return results


def fetch_page_text(url, max_chars=4000):
    """抓网页正文，返回纯文本，失败抛异常。"""
    if not url.startswith(("http://", "https://")):
        raise ValueError("只支持 http/https URL")
    r = requests.get(url, headers={"User-Agent": UA}, timeout=TIMEOUT)
    r.raise_for_status()
    ctype = r.headers.get("content-type", "")
    if "html" not in ctype and "text" not in ctype:
        raise ValueError(f"不支持的内容类型：{ctype or 'unknown'}")
    soup = BeautifulSoup(r.content, "lxml")
    for tag in soup(["script", "style", "noscript", "nav", "footer", "header", "aside"]):
        tag.decompose()
    text = " ".join(soup.get_text(" ").split())
    return text[:max_chars]
