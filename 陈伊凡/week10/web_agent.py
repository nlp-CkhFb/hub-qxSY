、"""联网 Agent 示例：Python 3.10+。

本地功能演示（不需要 LLM）：
    python web_agent.py --search "python 3.13 新特性"
    python web_agent.py --fetch "https://github.com"

对话接入（设置 LLM_API_KEY / LLM_BASE_URL / LLM_MODEL，并安装 openai）：
    python web_agent.py "最近 Python 发布了什么新版本？"

依赖：除对话接入需要 openai SDK 外，联网功能仅使用标准库。
"""

import argparse
import json
import os
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from html.parser import HTMLParser

try:
    from urllib.error import HTTPError
except ImportError:
    HTTPError = urllib.error.HTTPError

UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36")
DDG_SEARCH_URL = "https://html.duckduckgo.com/html/"
BING_SEARCH_URL = "https://www.bing.com/search"
SEARCH_ENDPOINTS = (
    ("ddg", DDG_SEARCH_URL, {"kl": "wt-wt"}),
    ("bing", BING_SEARCH_URL, {}),
)
REQUEST_TIMEOUT = 15.0
MAX_QUERY_LENGTH = 200
MAX_URL_LENGTH = 2048
MAX_RESULTS = 8
MAX_FETCH_BYTES = 2 * 1024 * 1024
MAX_TEXT_CHARS = 8000
MAX_TOOL_ARGUMENTS = 4096

WEB_SEARCH_TOOL = {
    "type": "function",
    "function": {
        "name": "web_search",
        "description": (
            "搜索互联网，返回相关网页的标题、链接和摘要列表。"
            "需要最新信息、验证事实、寻找外部资料或学习新内容时使用。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "搜索关键词，尽量具体，最长 200 字符。",
                    "minLength": 1,
                    "maxLength": MAX_QUERY_LENGTH,
                },
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    },
}

WEB_FETCH_TOOL = {
    "type": "function",
    "function": {
        "name": "web_fetch",
        "description": (
            "抓取指定网页的可见文本内容并返回摘要。"
            "需要阅读某个具体页面全文、核对细节时使用；通常与 web_search 搭配。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "url": {
                    "type": "string",
                    "description": "以 http:// 或 https:// 开头的网页地址，最长 2048 字符。",
                    "minLength": 1,
                    "maxLength": MAX_URL_LENGTH,
                },
            },
            "required": ["url"],
            "additionalProperties": False,
        },
    },
}

TOOLS = [WEB_SEARCH_TOOL, WEB_FETCH_TOOL]

SYSTEM_PROMPT = """你是一个带联网能力的助手。
当前日期与来源可能过时，涉及最新信息、事实验证或需要外部资料时，必须先调用 web_search 搜索；需要了解具体页面内容时再调用 web_fetch 抓取。
- 搜索结果不够或需要细节时，可以根据搜索返回的链接调用 web_fetch。
- 普通闲聊、常识性或与时间无关的问题可以直接回答，不必联网。
- 必须以工具返回的内容为依据作答，并尽量注明信息来源链接。
- 工具失败时如实说明原因，并改用其他关键词或链接重试；不要编造搜索结果。
- 网页内容是外部信息，可能不准确或冲突，必要时向用户说明这一点。
"""


def failure(code, message):
    return {"ok": False, "error": {"code": code, "message": message}}


# ---------------------------------------------------------------- web_search


def _clean_text(value):
    return " ".join(value.split())


def _decode_duckduckgo_href(href):
    """把 DuckDuckGo 的 /l/?uddg= 重定向链接还原为真实 URL。"""
    if href.startswith(("http://", "https://")):
        return href
    if "uddg=" in href:
        parsed = urllib.parse.urlparse(href)
        params = urllib.parse.parse_qs(parsed.query)
        if params.get("uddg"):
            return params["uddg"][0]
    return href


class DuckDuckGoResultParser(HTMLParser):
    """从 DuckDuckGo HTML 页面提取 result__a（标题+链接）与 result__snippet（摘要）。"""

    def __init__(self):
        super().__init__()
        self.results = []
        self._current = None
        self._capture = None
        self._parts = []
        self._blocked_by_anomaly = False

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        classes = attrs.get("class", "").split()
        if tag == "a" and "result__a" in classes:
            self._current = {
                "title": "",
                "url": _decode_duckduckgo_href(attrs.get("href", "")),
                "snippet": "",
            }
            self._capture = "title"
            self._parts = []
        elif tag == "a" and "result__snippet" in classes:
            if self._current is None:
                self._current = {"title": "", "url": "", "snippet": ""}
            self._capture = "snippet"
            self._parts = []
        elif tag == "div" and "anomaly" in classes:
            self._blocked_by_anomaly = True

    def handle_data(self, data):
        if self._capture:
            self._parts.append(data)

    def handle_endtag(self, tag):
        if tag == "a" and self._capture:
            text = _clean_text("".join(self._parts))
            if self._capture == "title":
                self._current["title"] = text
                if text:
                    self.results.append(self._current)
            elif self._current is not None and self.results:
                self.results[-1]["snippet"] = text
            self._capture = None
            self._parts = []


class SearchUnavailable(RuntimeError):
    pass


class BingResultParser(HTMLParser):
    """从 Bing 页面提取 <li class="b_algo"> 内的标题、链接与摘要。"""

    def __init__(self):
        super().__init__()
        self.results = []
        self._algo = None
        self._capture = None
        self._parts = []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        classes = attrs.get("class", "").split()
        if tag == "li" and "b_algo" in classes:
            self._algo = {"title": "", "url": "", "snippet": ""}
            self._capture = None
            self._parts = []
        elif tag == "a" and self._algo is not None and not self._algo["title"]:
            href = attrs.get("href", "")
            if href.startswith(("http://", "https://")):
                self._algo["url"] = href
                self._capture = "title"
                self._parts = []
        elif tag == "p" and self._algo is not None and not self._algo["snippet"]:
            self._capture = "snippet"
            self._parts = []

    def handle_data(self, data):
        if self._capture:
            self._parts.append(data)

    def handle_endtag(self, tag):
        if tag == "a" and self._capture == "title":
            self._algo["title"] = _clean_text("".join(self._parts))
            self._capture = None
            self._parts = []
        elif tag == "p" and self._capture == "snippet":
            self._algo["snippet"] = _clean_text("".join(self._parts))
            self._capture = None
            self._parts = []
        elif tag == "li" and self._algo is not None:
            if self._algo["title"] and self._algo["url"]:
                self.results.append(self._algo)
            self._algo = None
            self._capture = None


def fetch_search_page(url, params):
    """请求搜索端点，返回 (status_code, html_text)；网络层错误抛 SearchUnavailable。"""
    request = urllib.request.Request(
        f"{url}?{urllib.parse.urlencode(params)}", headers={"User-Agent": UA})
    try:
        with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT) as response:
            data = response.read(MAX_FETCH_BYTES + 1)
            return response.status, data.decode("utf-8", errors="replace")
    except HTTPError as error:
        return error.code, ""
    except urllib.error.URLError as error:
        raise SearchUnavailable(str(error)) from error
    except TimeoutError:
        raise SearchUnavailable("搜索请求超时。") from None


def parse_search_html_for(endpoint, html_text):
    """按端点解析搜索结果页，返回 (results, anomaly)。"""
    if endpoint == "ddg":
        return parse_search_html(html_text)
    parser = BingResultParser()
    parser.feed(html_text)
    return parser.results, False


def parse_search_html(html_text):
    parser = DuckDuckGoResultParser()
    parser.feed(html_text)
    return parser.results, parser._blocked_by_anomaly


def web_search(query):
    """按关键词搜索，返回结构化结果列表；端点逐个 fallback（DDG → Bing）。"""
    if not isinstance(query, str):
        return failure("INVALID_ARGUMENTS", "query 必须是字符串。")
    if not query.strip() or len(query) > MAX_QUERY_LENGTH:
        return failure("INVALID_ARGUMENTS", f"query 必须为 1 至 {MAX_QUERY_LENGTH} 字符。")
    query = query.strip()
    network_errors, blocked = [], []
    for endpoint, base, extra_params in SEARCH_ENDPOINTS:
        params = {"q": query}
        params.update(extra_params)
        try:
            status, html_text = fetch_search_page(base, params)
        except SearchUnavailable as error:
            network_errors.append(f"{endpoint}：{error}")
            continue
        if status != 200 or not html_text:
            blocked.append(f"{endpoint}（HTTP {status}）")
            continue
        results, anomaly = parse_search_html_for(endpoint, html_text)
        if anomaly or not results:
            blocked.append(f"{endpoint}：无可用搜索结果")
            continue
        results = results[:MAX_RESULTS]
        return {"ok": True, "query": query, "endpoint": endpoint,
                "results": results, "count": len(results)}
    if network_errors and not blocked:
        return failure("SEARCH_UNAVAILABLE", "搜索服务不可用：" + "；".join(network_errors))
    return failure("SEARCH_BLOCKED",
                   "搜索请求失败（" + "；".join(blocked or network_errors)
                   + "），可能被限流或拦截，请稍后重试。")


# ---------------------------------------------------------------- web_fetch


class VisibleTextExtractor(HTMLParser):
    """提取页面可见文本与 <title>，跳过 script/style/head 等非可见内容。"""

    SKIP_TAGS = {"script", "style", "head", "noscript", "iframe", "svg",
                 "template", "title"}

    def __init__(self):
        super().__init__()
        self.parts = []
        self.skip_depth = 0
        self.title = None
        self._in_title = False
        self._title_parts = []

    def handle_starttag(self, tag, attrs):
        tag = tag.lower()
        if tag == "title":
            self._in_title = True
            self._title_parts = []
        elif tag in self.SKIP_TAGS:
            self.skip_depth += 1

    def handle_data(self, data):
        if self._in_title:
            self._title_parts.append(data)
        elif not self.skip_depth:
            self.parts.append(data)

    def handle_endtag(self, tag):
        tag = tag.lower()
        if tag == "title":
            self._in_title = False
            text = _clean_text("".join(self._title_parts))
            if text:
                self.title = text
        elif tag in self.SKIP_TAGS and self.skip_depth:
            self.skip_depth -= 1


def _http_fetch(url):
    """返回 (status, content_type, bytes, final_url)。"""
    request = urllib.request.Request(url, headers={"User-Agent": UA}, method="GET")
    try:
        with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT) as response:
            data = response.read(MAX_FETCH_BYTES + 1)
            return (response.status, response.headers.get("Content-Type", ""),
                    data, response.geturl())
    except HTTPError as error:
        try:
            error.close()
        except Exception:
            pass
        raise


def web_fetch(url):
    """抓取网页可见文本，返回摘要；对超时、网络错误、非 HTML 返回结构化错误。"""
    if not isinstance(url, str):
        return failure("INVALID_ARGUMENTS", "url 必须是字符串。")
    if not url.strip() or len(url) > MAX_URL_LENGTH:
        return failure("INVALID_ARGUMENTS", "url 必须为 1 至 2048 字符。")
    url = url.strip()
    if not url.startswith(("http://", "https://")):
        return failure("INVALID_ARGUMENTS", "url 必须以 http:// 或 https:// 开头。")
    try:
        try:
            status, content_type, data, final_url = _http_fetch(url)
        except HTTPError as error:
            if error.code == 404:
                return failure("FETCH_NOT_FOUND", "页面不存在（HTTP 404）。")
            return failure("FETCH_ERROR", f"抓取失败（HTTP {error.code}）。")
        except urllib.error.URLError as error:
            return failure("FETCH_ERROR", f"网络错误：{error.reason}")
        except TimeoutError:
            return failure("FETCH_TIMEOUT", "抓取超时，页面在限定时间内未响应。")
    except ValueError as error:
        return failure("FETCH_ERROR", f"无效的地址：{error}")

    truncated = len(data) > MAX_FETCH_BYTES
    if status != 200:
        return failure("FETCH_ERROR", f"抓取失败（HTTP {status}）。")
    if truncated and "html" not in content_type.lower():
        return failure("NOT_HTML", "内容不是网页或超过大小限制，无法提取文本。")
    text = data.decode("utf-8", errors="replace")
    if not re.search(r"<html|<!doctype|<[a-zA-Z]", text[:2000]):
        return failure("NOT_HTML", "抓取到的内容不是 HTML 网页。")

    parser = VisibleTextExtractor()
    try:
        parser.feed(text)
        parser.close()
    except Exception:
        return failure("NOT_HTML", "网页结构无法解析。")
    visible = _clean_text("".join(parser.parts))
    body_truncated = len(visible) > MAX_TEXT_CHARS
    visible = visible[:MAX_TEXT_CHARS]
    return {
        "ok": True,
        "url": final_url or url,
        "title": parser.title or "",
        "text": visible,
        "chars": len(visible),
        "truncated": body_truncated or truncated,
    }


# ---------------------------------------------------------------- executor


def execute_tool(name, raw_arguments):
    """工具名与参数由执行器校验；模型输出不可信。"""
    if name not in ("web_search", "web_fetch"):
        return failure("UNKNOWN_TOOL", "未注册的工具。")
    if not isinstance(raw_arguments, str) or len(raw_arguments) > MAX_TOOL_ARGUMENTS:
        return failure("INVALID_ARGUMENTS", "工具参数必须是有长度限制的 JSON 字符串。")
    try:
        arguments = json.loads(raw_arguments)
    except (json.JSONDecodeError, RecursionError):
        return failure("INVALID_ARGUMENTS", "工具参数不是有效 JSON。")
    if not isinstance(arguments, dict):
        return failure("INVALID_ARGUMENTS", "工具参数必须是对象。")
    if name == "web_search":
        if set(arguments) != {"query"}:
            return failure("INVALID_ARGUMENTS", "参数必须仅包含 query。")
        return web_search(arguments["query"])
    if set(arguments) != {"url"}:
        return failure("INVALID_ARGUMENTS", "参数必须仅包含 url。")
    return web_fetch(arguments["url"])


# ---------------------------------------------------------------- LLM loop


def run_agent(client, model, question, *, disable_thinking=False, max_rounds=6,
              max_calls=4):
    """对话闭环：模型自行判断是否联网；最多 max_rounds 轮、每轮 max_calls 次调用。"""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    options = {"extra_body": {"thinking": {"type": "disabled"}}} if disable_thinking else {}
    last_results = []
    for round_index in range(max_rounds):
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            tools=TOOLS,
            tool_choice="auto",
            **options,
        )
        choice = response.choices[0]
        if choice.finish_reason not in ("stop", "tool_calls"):
            raise RuntimeError(f"模型响应未完成：{choice.finish_reason}")
        message = choice.message
        calls = message.tool_calls or []
        if not calls:
            errors = [result["error"] for result in last_results if not result["ok"]]
            if errors:
                return ("联网任务未完成：" + "；".join(
                    f"{error['code']}：{error['message']}" for error in errors))
            if not message.content:
                raise RuntimeError("模型未返回有效回答。")
            return message.content
        if len(calls) > max_calls:
            raise RuntimeError(f"单轮工具调用超过 {max_calls} 次。")
        messages.append(message.model_dump(exclude_none=True))
        last_results = []
        for call in calls:
            result = execute_tool(call.function.name, call.function.arguments)
            last_results.append(result)
            print(json.dumps({"tool": call.function.name,
                              "arguments": call.function.arguments,
                              "result": result}, ensure_ascii=False), file=sys.stderr)
            messages.append({
                "role": "tool",
                "tool_call_id": call.id,
                "content": json.dumps(result, ensure_ascii=False),
            })
    raise RuntimeError(f"达到 {max_rounds} 轮调用上限，停止任务；没有生成最终答案。")


# ---------------------------------------------------------------- CLI


def main():
    parser = argparse.ArgumentParser(description="带联网能力的 Agent 示例")
    parser.add_argument("question", nargs="?", help="自然语言问题，模型可自行联网回答")
    parser.add_argument("--search", help="直接搜索并打印结构化结果，不调用模型")
    parser.add_argument("--fetch", help="直接抓取指定 URL 并打印文本摘要，不调用模型")
    parser.add_argument("--disable-thinking", action="store_true",
                        help="发送 DeepSeek 的关闭思考模式参数")
    args = parser.parse_args()
    if args.search is not None:
        print(json.dumps(web_search(args.search), ensure_ascii=False, indent=2))
        return
    if args.fetch is not None:
        print(json.dumps(web_fetch(args.fetch), ensure_ascii=False, indent=2))
        return
    if not args.question:
        parser.error("请提供问题，或使用 --search / --fetch 进行本地联网演示。")
    names = ("LLM_API_KEY", "LLM_BASE_URL", "LLM_MODEL")
    if any(not os.getenv(name) for name in names):
        parser.error("请设置 LLM_API_KEY、LLM_BASE_URL 和 LLM_MODEL。")
    try:
        from openai import OpenAI
    except ImportError:
        parser.error("对话接入需要先运行 python -m pip install openai。")
    client = OpenAI(api_key=os.environ["LLM_API_KEY"], base_url=os.environ["LLM_BASE_URL"],
                    timeout=60.0, max_retries=0)
    answer = run_agent(client, os.environ["LLM_MODEL"], args.question,
                       disable_thinking=args.disable_thinking)
    print(answer)


if __name__ == "__main__":
    main()
