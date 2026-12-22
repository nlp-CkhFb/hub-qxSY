"""
web_search / fetch_page 工具：给「AI 鸡蛋雷达」用的联网检索能力。

为什么用 Bing RSS，而不是抓搜索结果页 HTML：
  实测这台机器的网络（2026-12-17）：
    - html.duckduckgo.com 超时；
    - 百度 / 搜狗能返回 200，但页面是混淆 HTML、反爬重，结构不稳定；
    - cn.bing.com/search?format=rss&q=... 返回标准 RSS XML，国内直连 0.3s，
      字段（title/link/description/pubDate）干净，免解析 HTML。
  所以主源是 Bing RSS；如果它挂了，另有 baidu/ddg 也不可用，就直接如实报告失败。

工具返回严格遵守课程第 9 讲的「工具返回值就是提示词」四条硬规则：
  1. 成功消息必带 来源 / 时间 / 单位（这里是链接与发布日期）；
  2. 长列表截断并说明总数；
  3. 「查不到」和「接口坏了」分开措辞；
  4. 失败消息写清 发生了什么 / 为什么 / 下一步，并显式写「不要编造」。
"""

import html
import re
import time
from email.utils import parsedate_to_datetime
from urllib.parse import urlparse
from xml.etree import ElementTree as ET

import requests

from . import messages as M

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.6",
    # 部分国内站点会重置 keep-alive 连接（实测 meetnewai.com 报 10054），
    # 显式 Connection: close 可以减少这类无谓的连接复用失败。
    "Connection": "close",
}

SEARCH_TIMEOUT = 12
FETCH_TIMEOUT = 15

# 同一关键词短时间内重复搜（模型常原样重试）就直接复用，省时间也少打扰搜索引擎。
_CACHE: dict[str, tuple[float, str]] = {}
CACHE_TTL = 600  # 秒


def _fmt_date(rfc822: str) -> str:
    """
    RSS 的 pubDate -> YYYY-MM-DD。

    坑：Bing 的 RSS 在中国区返回的是本地化日期，如
      "周三, 16 12月 2026 08:18:00 GMT"
    不是标准英文 RFC822（"Wed, 16 Dec 2026 ..."），parsedate_to_datetime 会失败。
    所以先试标准解析，失败再用正则按中文日期格式提取。模型对日期很敏感，
    给它 "2026-12-16" 比给 "周三, 16 12月 2026" 靠谱得多。
    """
    s = (rfc822 or "").strip()
    if not s:
        return ""
    try:
        return parsedate_to_datetime(s).strftime("%Y-%m-%d")
    except Exception:
        pass
    m = re.search(r"(\d{1,2})\s+(\d{1,2})月\s+(\d{4})", s)      # 16 12月 2026
    if m:
        d, mo, y = m.groups()
        return f"{y}-{int(mo):02d}-{int(d):02d}"
    m = re.search(r"(\d{4})年(\d{1,2})月(\d{1,2})日", s)         # 2026年12月16日
    if m:
        y, mo, d = m.groups()
        return f"{y}-{int(mo):02d}-{int(d):02d}"
    return s[:16]


def _clean(s: str) -> str:
    """去 HTML 标签、解实体、压缩空白。"""
    if not s:
        return ""
    s = re.sub(r"<[^>]+>", " ", s)
    s = html.unescape(s)
    return re.sub(r"\s+", " ", s).strip()


_TIME_WORD_RES = [
    re.compile(r"20\d{2}\s*年\s*\d{1,2}\s*月"),
    re.compile(r"20\d{2}\s*年"),
    re.compile(r"(?<!\d)20\d{2}[-/]\d{1,2}(?:[-/]\d{1,2})?(?!\d)"),
    re.compile(r"(最新|近期|最近|今天|现在|目前)"),
]


def _strip_time_words(query: str) -> str:
    """
    去掉查询里的时间修饰词，得到核心词。

    实测（2026-12-17 多次对照）：Bing 中文搜索加「2026年12月」这类时间词后
    结果会退化成泛站（AI工具集 / IBM / Google AI / Kimi / 元宝）；
    去掉时间词只留「AI 免费 API 额度」后，返回的全是免费额度汇总页
    （MeetNewAI / 掘金99项 / 智谱 / 硅基流动等）。
    所以这里生成「核心词优先 + 原词补充」两个变体一起搜，去重合并。
    """
    q = query
    for pat in _TIME_WORD_RES:
        q = pat.sub(" ", q)
    return re.sub(r"\s+", " ", q).strip()


def _bing_rss(q: str, count: int) -> list[dict]:
    """请求 Bing RSS 并解析为 [{title, link, desc, date}]。异常向上抛。"""
    resp = requests.get(
        "https://cn.bing.com/search",
        params={"format": "rss", "q": q, "count": str(count)},
        headers=HEADERS,
        timeout=SEARCH_TIMEOUT,
    )
    if resp.status_code >= 400:
        raise RuntimeError(f"HTTP {resp.status_code}")
    root = ET.fromstring(resp.content)
    out = []
    for it in root.findall(".//item"):
        out.append({
            "title": _clean(it.findtext("title") or ""),
            "link": (it.findtext("link") or "").strip(),
            "desc": _clean(it.findtext("description") or ""),
            "date": _fmt_date(it.findtext("pubDate") or ""),
        })
    return out


def _fail(tag, reason, next_steps, error_type="exec_error", latency_ms=0):
    return {
        "ok": False,
        "content": M.fail_block(tag, reason, next_steps),
        "error_type": error_type,
        "latency_ms": latency_ms,
        "data": None,
    }


def web_search(query: str, limit: int = 5) -> dict:
    """
    搜索网页并返回标题 / 链接 / 日期 / 摘要。

    query: 搜索关键词（中文效果最好）
    limit: 返回条数，默认 5，最多 10
    """
    t0 = time.perf_counter()
    tag = "搜索"

    if not isinstance(query, str) or not query.strip():
        return {
            "ok": False,
            "content": M.param_block("web_search", "query", "非空字符串", query or ""),
            "error_type": "exec_error",
            "latency_ms": 0,
            "data": None,
        }
    query = query.strip()
    try:
        limit = int(limit)
    except (TypeError, ValueError):
        limit = 5
    limit = max(1, min(10, limit))

    cache_key = f"{query}|{limit}"
    hit = _CACHE.get(cache_key)
    if hit and (time.time() - hit[0]) < CACHE_TTL:
        return {"ok": True, "content": hit[1], "error_type": None,
                "latency_ms": 0, "data": None, "cached": True}

    # 核心词优先 + 原词补充：去时间修饰词后的查询通常准得多，原词用于兜底补充。
    core_query = _strip_time_words(query)
    variants = []
    if core_query and core_query != query and len(core_query) >= 2:
        variants.append(core_query)
    variants.append(query)

    merged: list[dict] = []
    seen_links: set[str] = set()
    last_kind = None
    last_err: Exception | None = None
    for q in variants:
        try:
            items = _bing_rss(q, limit)
        except requests.Timeout as e:
            last_kind, last_err = "timeout", e
            continue
        except Exception as e:  # 含 requests 异常、HTTP>=400、RSS 解析失败
            last_kind, last_err = "exec", e
            continue
        for it in items:
            key = (it.get("link") or "").rstrip("/").lower()
            if key and key not in seen_links:
                seen_links.add(key)
                merged.append(it)
        if len(merged) >= limit:
            break

    ms = int((time.perf_counter() - t0) * 1000)

    if not merged:
        if last_kind == "timeout":
            return _fail(tag, f"搜索请求超时（超过 {SEARCH_TIMEOUT} 秒未返回）。",
                         ["重试一次；仍超时就换一个更短的关键词，或如实告诉用户暂时搜不到。"],
                         "timeout", ms)
        if last_kind == "exec":
            return _fail(tag, f"搜索接口请求失败：{type(last_err).__name__}: {last_err}",
                         ["重试一次；仍失败就如实说明搜索接口不可用，不要编造结果。"],
                         "exec_error", ms)
        return {
            "ok": False,
            "content": M.empty_block(
                "搜索",
                f"「{query}」的搜索结果",
                ["关键词太窄或太生僻", "搜索引擎本次没有返回结果"],
                ["换一个更通用的关键词（如去掉年份、换同义词）再试一次",
                 "仍无结果就如实告诉用户没搜到，不要凭记忆编造"],
            ),
            "error_type": "empty",
            "latency_ms": ms,
            "data": None,
        }

    rows, note = M.truncate_list(merged, limit)
    lines = [f"【{tag}】「{query}」共找到 {len(merged)} 条结果"]
    for i, it in enumerate(rows, 1):
        title = it.get("title") or ""
        link = it.get("link") or ""
        desc = it.get("desc") or ""
        date = it.get("date") or ""
        if len(desc) > 140:
            desc = desc[:140] + "…"
        lines.append(f"[{i}] {title}")
        lines.append(f"    链接：{link}")
        if date:
            lines.append(f"    日期：{date}")
        if desc:
            lines.append(f"    摘要：{desc}")
    if note:
        lines.append(note)
    lines.append(f"来源：Bing 搜索（RSS） · 时间：{M.now_str()}")
    lines.append("提示：摘要只是搜索片段，可能不完整；需要核实细节时用 fetch_page 打开链接。")

    content = "\n".join(lines)
    _CACHE[cache_key] = (time.time(), content)
    return {"ok": True, "content": content, "error_type": None,
            "latency_ms": ms, "data": None}


def _html_to_text(raw: bytes, content_type: str = "") -> tuple[str, str]:
    enc = None
    m = re.search(r"charset=([\w-]+)", content_type or "", re.I)
    if m:
        enc = m.group(1)
    text = None
    for e in (enc, "utf-8", "gbk", "gb18030"):
        if not e:
            continue
        try:
            text = raw.decode(e)
            break
        except Exception:
            continue
    if text is None:
        text = raw.decode("utf-8", "ignore")

    tm = re.search(r"<title[^>]*>(.*?)</title>", text, re.S | re.I)
    title = _clean(tm.group(1)) if tm else ""
    body = re.sub(r"<(script|style|noscript)[^>]*>.*?</\1>", " ", text, flags=re.S | re.I)
    body = re.sub(r"<[^>]+>", " ", body)
    body = _clean(body)
    return title, body


def fetch_page(url: str, max_chars: int = 1200) -> dict:
    """抓取一个网页的标题和正文片段（给模型核实搜索摘要用）。"""
    t0 = time.perf_counter()
    tag = "网页"

    if not isinstance(url, str) or not url.strip():
        return {
            "ok": False,
            "content": M.param_block("fetch_page", "url", "http/https 链接", url or ""),
            "error_type": "exec_error",
            "latency_ms": 0,
            "data": None,
        }
    url = url.strip()
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        # 明确拒绝 file:// 等协议：只允许公网 http/https，避免被诱导读本机文件。
        return {
            "ok": False,
            "content": M.param_block("fetch_page", "url", "http/https 链接", url,
                                     "https://example.com/news"),
            "error_type": "exec_error",
            "latency_ms": 0,
            "data": None,
        }
    try:
        max_chars = int(max_chars)
    except (TypeError, ValueError):
        max_chars = 1200
    max_chars = max(200, min(4000, max_chars))

    # 实测部分中文站点会直接重置连接（10054）；给一次短间隔重试，仍失败就换链接。
    resp = None
    last_kind = "exec"
    last_err: Exception | None = None
    for attempt in range(2):
        try:
            resp = requests.get(url, headers=HEADERS, timeout=FETCH_TIMEOUT,
                                allow_redirects=True)
            break
        except requests.Timeout as e:
            last_kind, last_err = "timeout", e
        except requests.RequestException as e:
            last_kind, last_err = "exec", e
        if attempt == 0:
            time.sleep(0.6)

    if resp is None:
        ms = int((time.perf_counter() - t0) * 1000)
        if last_kind == "timeout":
            return _fail(tag, f"抓取网页超时（超过 {FETCH_TIMEOUT} 秒）。",
                         ["换搜索结果里的另一个链接；或直接依据搜索摘要，并说明未核实。"],
                         "timeout", ms)
        return _fail(tag, f"抓取网页失败：{type(last_err).__name__}: {last_err}",
                     ["换另一个链接；或如实说明该页面无法访问，不要编造页面内容。"],
                     "exec_error", ms)

    ms = int((time.perf_counter() - t0) * 1000)
    if resp.status_code >= 400:
        return _fail(tag, f"网页返回错误（HTTP {resp.status_code}）。",
                     ["换搜索结果里的另一个链接；不要编造这个页面的内容。"],
                     "exec_error", ms)

    title, body = _html_to_text(resp.content, resp.headers.get("content-type", ""))
    if not body or len(body) < 30:
        return {
            "ok": False,
            "content": M.empty_block(
                "网页", f"{url} 的正文",
                ["页面可能由脚本动态渲染", "页面可能需要登录或拒绝爬取"],
                ["换另一个搜索结果链接", "或直接依据搜索摘要作答并说明未核实"],
            ),
            "error_type": "empty",
            "latency_ms": ms,
            "data": None,
        }

    clipped = body[:max_chars]
    suffix = "…" if len(body) > max_chars else ""
    content = M.ok_block(
        "网页",
        title or url,
        lines=[f"正文片段：{clipped}{suffix}"],
        source=f"网页原文（{parsed.netloc}）",
        as_of=M.now_str(),
        note="注意：这是抓取到的文本片段，可能含导航/广告等噪声；引用时以原文链接为准。",
    )
    return {"ok": True, "content": content, "error_type": None,
            "latency_ms": ms, "data": None}
