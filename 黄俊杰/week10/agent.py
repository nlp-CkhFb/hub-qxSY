"""week10 作业：有联网搜索能力的 Agent（单文件）。

工具：web_search（Bing HTML）/ fetch_url（抓取网页正文）
后端：auto / api / mock
  - auto：有 LLM_API_KEY 时走 OpenAI 兼容 API，否则走离线 RuleLLM
  - api：强制真实模型
  - mock：离线规则后端，仍会执行真实的 web_search / fetch_url

用法：
  python agent.py "DeepSeek 是什么公司？"
  python agent.py "上海今天天气" --json
  python agent.py --backend api "2026 年春节是哪天？"
"""

import argparse
import ast
import base64
import html
import json
import math
import operator
import os
import re
import sys
import time
from datetime import datetime
from html.parser import HTMLParser
from urllib.parse import parse_qs, urlparse
from zoneinfo import ZoneInfo

import requests

SYSTEM = """你是一个有联网搜索能力的助手。
可用工具：web_search（搜索网页）、fetch_url（抓取网页正文）、
calculator（数学计算）、get_datetime（当前日期时间）。
需要最新信息、事实核查或不确定的问题时先调用 web_search；
需要看正文时再调用 fetch_url；计算和日期问题用对应工具。
回答时给出依据和链接，不要编造。最多 6 步。"""


def ok(content):
    return {"ok": True, "content": str(content), "error_type": None}


def err(content, error_type="exec_error"):
    return {"ok": False, "content": str(content), "error_type": error_type}


def _get(url, params=None, timeout=20):
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                      "(KHTML, like Gecko) Chrome/120.0 Safari/537.36",
        "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
    }
    last = None
    for trust_env in (False, True):
        s = requests.Session()
        s.trust_env = trust_env
        s.proxies = {"http": None, "https": None} if not trust_env else {}
        try:
            r = s.get(url, params=params, headers=headers, timeout=timeout)
            if r.status_code < 400:
                return r
            last = f"HTTP {r.status_code}"
        except Exception as e:
            last = f"{type(e).__name__}: {e}"
    raise RuntimeError(last or "请求失败")


def _decode_bing_url(href):
    href = html.unescape(href)
    if "/ck/a" in href:
        u = parse_qs(urlparse(href).query).get("u", [""])[0]
        if u.startswith("a1"):
            try:
                return base64.urlsafe_b64decode(u[2:] + "=" * (-len(u[2:]) % 4)).decode("utf-8", "ignore")
            except Exception:
                pass
    return href


def _strip_tags(s):
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<.*?>", "", s))).strip()


def web_search(query, max_results=5):
    if not query.strip():
        return err("query 不能为空", "invalid_args")
    max_results = max(1, min(int(max_results), 10))
    try:
        r = _get("https://www.bing.com/search",
                 params={"q": query, "count": max_results, "setlang": "zh-Hans"})
        items = []
        for m in re.finditer(r'<li[^>]*class="b_algo"[^>]*>(.*?)</li>', r.text, re.S):
            block = m.group(1)
            h = re.search(r"<h2[^>]*>(.*?)</h2>", block, re.S)
            a = re.search(r'<a[^>]*href="([^"]+)"', block)
            p = re.search(r"<p[^>]*>(.*?)</p>", block, re.S)
            if not h or not a:
                continue
            items.append({
                "title": _strip_tags(h.group(1)),
                "url": _decode_bing_url(a.group(1)),
                "snippet": _strip_tags(p.group(1)) if p else "",
            })
            if len(items) >= max_results:
                break
        if not items:
            return err("搜索结果为空；Bing 页面结构可能已变化", "empty")
        return ok(json.dumps({"query": query, "results": items}, ensure_ascii=False))
    except Exception as e:
        return err(f"搜索失败：{e}", "network_error")


class _TextParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.skip = 0
        self.parts = []
        self.in_title = False
        self.title = ""

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style", "noscript"):
            self.skip += 1
        elif tag == "title":
            self.in_title = True

    def handle_endtag(self, tag):
        if tag in ("script", "style", "noscript") and self.skip:
            self.skip -= 1
        elif tag == "title":
            self.in_title = False

    def handle_data(self, data):
        if self.in_title:
            self.title += data
        elif not self.skip:
            self.parts.append(data)


def fetch_url(url, max_chars=800):
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        return err("只支持 http/https 链接", "invalid_args")
    try:
        r = _get(url, timeout=25)
    except Exception as e:
        return err(f"抓取失败：{e}", "network_error")
    ctype = r.headers.get("Content-Type", "")
    if "html" not in ctype and "text" not in ctype:
        return err(f"不支持的内容类型：{ctype}", "unsupported")
    r.encoding = r.apparent_encoding or r.encoding
    parser = _TextParser()
    try:
        parser.feed(r.text[:500000])
    except Exception as e:
        return err(f"解析失败：{e}", "parse_error")
    text = re.sub(r"\s+", " ", " ".join(parser.parts)).strip()
    return ok(f"标题：{parser.title.strip()}\n正文：{text[:max_chars]}")


_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv,
        ast.Mod: operator.mod, ast.Pow: operator.pow}
_FUNCS = {"sqrt": math.sqrt, "abs": abs, "round": round, "min": min, "max": max}


def _eval(node):
    if isinstance(node, ast.Expression):
        return _eval(node.body)
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        if isinstance(node.op, ast.Pow) and abs(_eval(node.right)) > 100:
            raise ValueError("指数绝对值不能超过 100")
        return _OPS[type(node.op)](_eval(node.left), _eval(node.right))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        value = _eval(node.operand)
        return value if isinstance(node.op, ast.UAdd) else -value
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCS:
        return _FUNCS[node.func.id](*[_eval(a) for a in node.args])
    raise ValueError("表达式只允许数字、四则运算和 sqrt/abs/round/min/max")


def calculator(expression):
    if not isinstance(expression, str) or not expression.strip():
        return err("expression 不能为空", "invalid_args")
    if len(expression) > 200:
        return err("表达式超过 200 字符", "invalid_args")
    try:
        value = _eval(ast.parse(expression.strip(), mode="eval"))
    except ZeroDivisionError:
        return err("除数不能为 0", "math_error")
    except Exception as e:
        return err(f"计算失败：{e}", "invalid_expression")
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    return ok(f"{value:.10g}" if isinstance(value, float) else value)


def get_datetime(timezone="Asia/Shanghai"):
    try:
        now = datetime.now(ZoneInfo(timezone))
    except Exception:
        return err(f"无效时区：{timezone}", "invalid_args")
    week = "一二三四五六日"[now.weekday()]
    return ok(now.strftime("%Y-%m-%d %H:%M:%S") + f" 星期{week}（{timezone}）")


TOOLS = {}


def tool(name, description, parameters):
    def deco(fn):
        TOOLS[name] = {
            "schema": {"type": "function", "function": {
                "name": name, "description": description, "parameters": parameters}},
            "fn": fn,
        }
        return fn
    return deco


tool("web_search", "联网搜索网页，返回标题、链接和摘要",
     {"type": "object", "properties": {
         "query": {"type": "string", "description": "搜索关键词"},
         "max_results": {"type": "integer", "description": "返回条数，默认 5，最多 10"}},
      "required": ["query"]})(web_search)

tool("fetch_url", "抓取网页正文，用于阅读搜索结果中的页面",
     {"type": "object", "properties": {
         "url": {"type": "string", "description": "http/https 链接"}},
      "required": ["url"]})(fetch_url)

tool("calculator", "计算数学表达式，支持 + - * / // % **、括号、sqrt/abs/round/min/max",
     {"type": "object", "properties": {"expression": {
         "type": "string", "description": "要计算的表达式，例如 (12.5+7.5)*3"}},
      "required": ["expression"]})(calculator)

tool("get_datetime", "获取当前日期、时间和星期",
     {"type": "object", "properties": {"timezone": {
         "type": "string", "description": "IANA 时区，默认 Asia/Shanghai"}}})(get_datetime)


def schemas():
    return [t["schema"] for t in TOOLS.values()]


def call_tool(name, args):
    if name not in TOOLS:
        return err(f"未知工具：{name}", "unknown_tool")
    try:
        return TOOLS[name]["fn"](**args)
    except TypeError as e:
        return err(f"参数不匹配：{e}", "invalid_args")
    except Exception as e:
        return err(f"{type(e).__name__}: {e}")


_WEB_KW = ("天气", "新闻", "搜索", "查", "最新", "是谁", "什么", "哪", "多少",
           "介绍", "公司", "股价", "春节", "节日", "发布", "技术报告", "模型")


def _extract_expr(q):
    m = re.search(r"[-+]?\(?\d[\d\s.+\-*/%()]*", q)
    if not m:
        return ""
    expr = m.group(0).strip()
    return expr if re.search(r"[+\-*/%]", expr) else ""


def _plan(q):
    expr = _extract_expr(q)
    if expr and any(k in q for k in ("算", "计算", "等于")):
        return [("calculator", {"expression": expr})]
    if any(k in q for k in ("今天", "几号", "日期", "星期", "时间")) and not any(k in q for k in _WEB_KW):
        return [("get_datetime", {})]
    return [("web_search", {"query": q, "max_results": 5})]


class RuleLLM:
    """无 API key 的后端：按问题选工具，搜索后抓第一条结果，再用结果拼答案。"""

    name = "mock"

    def __init__(self):
        self.reset()

    def reset(self):
        self.stage = 0
        self.plan = []
        self.search = []
        self.page = ""
        self.last = ""

    @staticmethod
    def _content(msg):
        try:
            return json.loads(msg).get("content", "")
        except Exception:
            return msg

    def chat(self, messages, tools=None):
        q = next((m["content"] for m in messages if m["role"] == "user"), "")
        tools_seen = [m.get("content", "") for m in messages if m["role"] == "tool"]
        if self.stage == 0:
            self.plan = _plan(q)
            name, args = self.plan[0]
            self.stage = 1
            return self._call(name, args)
        if self.stage == 1 and self.plan[0][0] == "web_search":
            try:
                data = json.loads(self._content(tools_seen[-1]))
                self.search = data.get("results", [])
            except Exception:
                self.search = []
            if self.search:
                self.stage = 2
                return self._call("fetch_url", {"url": self.search[0]["url"]})
            self.last = self._content(tools_seen[-1])
            self.stage = 3
            return {"content": self._answer(), "tool_calls": []}
        if self.stage == 1:
            self.last = self._content(tools_seen[-1])
            self.stage = 3
            return {"content": self._answer(), "tool_calls": []}
        if self.stage == 2:
            self.page = self._content(tools_seen[-1])
            self.stage = 3
        return {"content": self._answer(), "tool_calls": []}

    @staticmethod
    def _call(name, args):
        return {"content": "", "tool_calls": [{
            "id": f"mock_{name}", "type": "function",
            "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}}]}

    def _answer(self):
        if self.search:
            lines = ["搜索结果："]
            for i, r in enumerate(self.search[:5], 1):
                lines.append(f"{i}. {r['title']}\n   {r['url']}\n   {r['snippet']}")
            if self.page:
                lines.append("\n页面：\n" + self.page[:500])
            return "\n".join(lines)
        return "结果：" + (self.last or "没有拿到工具结果。")


class APIBackend:
    """OpenAI 兼容接口：DeepSeek / vLLM / 网关。"""

    name = "api"

    def __init__(self):
        self.key = os.getenv("LLM_API_KEY") or os.getenv("DEEPSEEK_API_KEY")
        if not self.key:
            raise RuntimeError("未配置 LLM_API_KEY（或 DEEPSEEK_API_KEY）")
        self.base = os.getenv("LLM_BASE_URL", "https://api.deepseek.com").rstrip("/")
        self.model = os.getenv("LLM_MODEL", "deepseek-chat")

    def chat(self, messages, tools=None):
        payload = {"model": self.model, "messages": messages, "temperature": 0}
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        r = requests.post(f"{self.base}/chat/completions",
                          headers={"Authorization": f"Bearer {self.key}"},
                          json=payload, timeout=120)
        if r.status_code >= 400:
            raise RuntimeError(f"API {r.status_code}: {r.text[:300]}")
        msg = r.json()["choices"][0]["message"]
        return {"content": msg.get("content") or "",
                "tool_calls": msg.get("tool_calls") or []}


def make_backend(name):
    if name == "mock":
        return RuleLLM()
    if name == "api":
        return APIBackend()
    return APIBackend() if (os.getenv("LLM_API_KEY") or os.getenv("DEEPSEEK_API_KEY")) else RuleLLM()


def run(question, backend, max_steps=6, trace=True):
    if hasattr(backend, "reset"):
        backend.reset()
    started = time.perf_counter()
    messages = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": question}]
    steps = []

    for step in range(1, max_steps + 1):
        res = backend.chat(messages, schemas())
        calls = res.get("tool_calls") or []
        if not calls:
            return _finish(question, backend, res.get("content", ""), steps, started)

        messages.append({"role": "assistant", "content": res.get("content", ""),
                         "tool_calls": calls})
        for c in calls:
            fn = c["function"]
            try:
                args = json.loads(fn.get("arguments") or "{}")
            except json.JSONDecodeError:
                args, out = {}, err("工具参数不是合法 JSON", "parse_error")
            else:
                out = call_tool(fn["name"], args)
            messages.append({"role": "tool", "tool_call_id": c["id"],
                             "content": json.dumps(out, ensure_ascii=False)})
            steps.append({"step": len(steps) + 1, "tool": fn["name"], "args": args,
                          "ok": out["ok"], "observation": out["content"][:500],
                          "error_type": out.get("error_type")})
            if trace:
                flag = "OK " if out["ok"] else f"ERR({out['error_type']})"
                print(f"[step {len(steps)}] {fn['name']} "
                      f"{json.dumps(args, ensure_ascii=False)}")
                print(f"          {flag}  {str(out['content'])[:160]}")

    messages.append({"role": "user", "content": "请根据上面的网页结果直接回答，不要再调用工具。"})
    res = backend.chat(messages, None)
    return _finish(question, backend, res.get("content", ""), steps, started, forced=True)


def _finish(question, backend, answer, steps, started, forced=False):
    return {"question": question, "backend": backend.name,
            "answer": (answer or "").strip(), "steps": steps,
            "step_count": len(steps),
            "error_count": sum(not s["ok"] for s in steps),
            "elapsed_ms": int((time.perf_counter() - started) * 1000),
            "forced_summary": forced}


def main():
    ap = argparse.ArgumentParser(description="week10 联网搜索 Agent")
    ap.add_argument("question", nargs="?", help="要问的问题")
    ap.add_argument("--backend", choices=["auto", "api", "mock"], default="auto")
    ap.add_argument("--max-steps", type=int, default=6)
    ap.add_argument("--json", action="store_true", help="只输出轨迹 JSON")
    ap.add_argument("--quiet", action="store_true", help="不打印每步")
    ap.add_argument("--save", default="", help="把轨迹保存为 JSON 文件")
    args = ap.parse_args()
    if not args.question:
        ap.error("请提供问题，例如：DeepSeek 是什么公司？")

    try:
        backend = make_backend(args.backend)
    except Exception as e:
        print(f"后端初始化失败：{e}")
        return 1

    if not args.json:
        print(f"[backend] {backend.name}")
    traj = run(args.question, backend, args.max_steps, trace=not (args.quiet or args.json))
    if args.save:
        with open(args.save, "w", encoding="utf-8") as f:
            json.dump(traj, f, ensure_ascii=False, indent=2)
        if not args.json:
            print(f"[saved] {args.save}")
    if args.json:
        print(json.dumps(traj, ensure_ascii=False, indent=2))
    else:
        print(f"\n[answer] {traj['answer']}")
        print(f"[stats] {traj['step_count']} 步 / 失败 {traj['error_count']} 次 / "
              f"{traj['elapsed_ms']}ms")
    return 0


if __name__ == "__main__":
    sys.exit(main())
