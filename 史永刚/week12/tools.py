"""工具注册表：web_search / fetch_page / calculator / get_datetime / search_notes / read_skill_file / dispatch_subagent。"""

import ast
import json
import operator
import re
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from search import bing_news_search, bing_search, fetch_page_text
from skills.registry import SKILLS_DIR

ROOT = Path(__file__).resolve().parent
TOOLS = {}


def tool(name, description, parameters):
    def deco(fn):
        TOOLS[name] = {
            "schema": {"type": "function",
                       "function": {"name": name, "description": description,
                                    "parameters": parameters}},
            "fn": fn,
        }
        return fn
    return deco


def ok(content):
    return {"ok": True, "content": str(content), "error_type": None}


def err(content, error_type="exec_error"):
    return {"ok": False, "content": str(content), "error_type": error_type}


def schemas():
    return [t["schema"] for t in TOOLS.values()]


def call(name, args):
    if name not in TOOLS:
        return err(f"未知工具：{name}")
    try:
        return TOOLS[name]["fn"](**args)
    except TypeError as e:
        return err(f"参数不匹配：{e}")
    except Exception as e:
        return err(f"{type(e).__name__}: {e}")


# ── 联网搜索 ─────────────────────────────────────────────────────────────

def format_results(results):
    lines = []
    for i, r in enumerate(results, 1):
        snippet = " ".join(r["snippet"].split())[:300]
        lines.append(f"{i}. {r['title']}\n   {r['url']}\n   {snippet}")
    return "\n".join(lines)


_STOP_WORDS = ("的", "了", "是", "和", "与", "及", "在", "有什么", "什么", "如何",
               "怎么", "最新", "进展", "趋势", "发展", "报告", "分析", "研究",
               "情况", "现状", "技术", "行业", "市场", "前景", "消息")


def _keywords(query):
    def extract(text):
        terms = re.findall(r"[a-z][a-z0-9._-]+", text)
        zh = re.sub(r"[^\u4e00-\u9fff]", "", text)
        terms += [zh[i:i + 2] for i in range(len(zh) - 1)]
        return [t for t in dict.fromkeys(terms) if len(t) >= 2]

    q = (query or "").lower()
    for w in _STOP_WORDS:
        q = q.replace(w, " ")
    return extract(q) or extract((query or "").lower())


def _filter_relevant(query, results):
    terms = _keywords(query)
    if not terms:
        return results
    keep = []
    for r in results:
        text = (r.get("title", "") + " " + r.get("snippet", "")).lower()
        if any(t in text for t in terms):
            keep.append(r)
    return keep


@tool("web_search", "用 Bing 新闻搜索（RSS）联网查询，返回标题、直链、日期和摘要",
      {"type": "object", "properties": {
          "query": {"type": "string", "description": "搜索关键词"},
          "count": {"type": "integer", "description": "返回条数，默认 5"}},
       "required": ["query"]})
def web_search(query, count=5):
    errors = []
    n = max(count * 2, 5)
    for fn in (bing_news_search, bing_search):
        try:
            results = fn(query, n)
        except Exception as e:
            errors.append(f"{fn.__name__}: {type(e).__name__}: {e}")
            continue
        results = _filter_relevant(query, results)
        if results:
            return ok(format_results(results[:count]))
    if errors:
        return err("搜索失败：" + "；".join(errors), "network")
    return err("没有搜索到结果", "empty")


@tool("fetch_page", "抓取一个网页的正文，用于摘要信息不够时深入阅读",
      {"type": "object", "properties": {
          "url": {"type": "string", "description": "搜索结果里的 http(s) URL"},
          "max_chars": {"type": "integer", "description": "最多返回多少字符，默认 2000"}},
       "required": ["url"]})
def fetch_page(url, max_chars=2000):
    try:
        text = fetch_page_text(url, max_chars=max_chars)
    except ValueError as e:
        return err(str(e), "bad_url")
    except Exception as e:
        return err(f"抓取失败：{type(e).__name__}: {e}", "network")
    if not text.strip():
        return err("页面没有可读正文", "empty")
    return ok(text)


# ── 计算器 ───────────────────────────────────────────────────────────────

_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv,
        ast.Mod: operator.mod, ast.Pow: operator.pow}
_FUNCS = {"sqrt": lambda x: x ** 0.5, "abs": abs, "round": round,
          "min": min, "max": max}


def _eval(node):
    if isinstance(node, ast.Expression):
        return _eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.left), _eval(node.right))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        val = _eval(node.operand)
        return +val if isinstance(node.op, ast.UAdd) else -val
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCS:
        return _FUNCS[node.func.id](*[_eval(a) for a in node.args])
    raise ValueError("表达式里只能有数字、四则运算和 sqrt/abs/round/min/max")


@tool("calculator", "计算数学表达式，支持 + - * / // % **、括号和 sqrt/abs/round/min/max",
      {"type": "object", "properties": {"expression": {"type": "string"}},
       "required": ["expression"]})
def calculator(expression):
    if len(expression) > 200:
        return err("表达式过长")
    try:
        value = _eval(ast.parse(expression, mode="eval"))
    except Exception as e:
        return err(f"计算失败：{e}")
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    return ok(f"{value:.10g}" if isinstance(value, float) else value)


# ── 时间 ─────────────────────────────────────────────────────────────────

@tool("get_datetime", "获取当前日期、时间和星期",
      {"type": "object", "properties": {"timezone": {"type": "string",
       "description": "IANA 时区，默认 Asia/Shanghai"}}})
def get_datetime(timezone="Asia/Shanghai"):
    try:
        now = datetime.now(ZoneInfo(timezone))
    except Exception:
        return err(f"无效时区：{timezone}")
    week = "一二三四五六日"[now.weekday()]
    return ok(now.strftime("%Y-%m-%d %H:%M:%S") + f" 星期{week}（{timezone}）")


# ── 本地笔记 ─────────────────────────────────────────────────────────────

_STOP = {"什么", "怎么", "如何", "一下", "请问", "帮我", "解释", "搜索",
         "查一下", "概念", "笔记", "是", "的", "了", "吗", "呢", "和", "与"}


def _terms(query):
    terms = re.findall(r"[A-Za-z][A-Za-z0-9_\-]+", query)
    zh = re.sub(r"[^\u4e00-\u9fff]", "", query)
    terms += [zh[i:i + 2] for i in range(len(zh) - 1)]
    return [t for t in dict.fromkeys(terms) if t.lower() not in _STOP]


@tool("search_notes", "在本地课程笔记中检索 RAG、图谱、Agent 等概念",
      {"type": "object", "properties": {"query": {"type": "string"}},
       "required": ["query"]})
def search_notes(query):
    notes = json.loads((ROOT / "notes.json").read_text(encoding="utf-8"))
    terms = _terms(query)
    scored = []
    for n in notes:
        text = f"{n['title']} {n['content']} {' '.join(n.get('tags', []))}".lower()
        score = sum(text.count(t.lower()) for t in terms)
        score += 3 * sum(t.lower() in n["title"].lower() for t in terms)
        if score:
            scored.append((score, n))
    if not scored:
        return ok("笔记里没有找到相关内容。")
    scored.sort(key=lambda x: -x[0])
    lines = [f"[{n['title']}]（score={s}）{n['content'][:120]}" for s, n in scored[:3]]
    return ok("\n".join(lines))


@tool("read_skill_file", "按需读取技能目录下的参考文件（references/ 或 scripts/ 里的文本）",
      {"type": "object", "properties": {
          "skill": {"type": "string", "description": "技能名，如 research_brief"},
          "path": {"type": "string", "description": "技能目录内的相对路径，如 references/source_quality.md"}},
       "required": ["skill", "path"]})
def read_skill_file(skill, path):
    base = (SKILLS_DIR / skill).resolve()
    p = (base / path).resolve()
    if p != base and base not in p.parents:
        return err("路径越界：只能读技能目录")
    if not p.is_file():
        return err(f"技能文件不存在：{path}")
    return ok(p.read_text(encoding="utf-8")[:6000])


@tool("dispatch_subagent", "把独立子任务派发给子 agent；子 agent 有独立上下文和工具集，只返回最终结果",
      {"type": "object", "properties": {
          "task": {"type": "string", "description": "子任务描述，要自包含（子 agent 看不到当前对话）"},
          "max_steps": {"type": "integer", "description": "子 agent 最多步数，默认 8"}},
       "required": ["task"]})
def dispatch_subagent(task, max_steps=8):
    from agent import run_subagent

    task = (task or "").strip()
    if not task:
        return err("task 不能为空", "bad_args")
    try:
        sub = run_subagent(task, max_steps=max(1, min(int(max_steps or 8), 12)))
    except Exception as e:
        return err(f"子 agent 失败：{type(e).__name__}: {e}")

    steps = sub.get("steps") or []
    counts = {}
    for s in steps:
        counts[s["tool"]] = counts.get(s["tool"], 0) + 1
    summary = "、".join(f"{k}×{v}" for k, v in counts.items())
    content = (f"[子 agent] {sub.get('step_count', 0)} 步；"
               f"技能={sub.get('skills', {}).get('matched') or '无'}；工具={summary}\n"
               f"{sub.get('answer', '')}")
    return {"ok": True, "content": content, "error_type": None,
            "data": {"steps": steps, "skills": sub.get("skills"),
                     "self_check": sub.get("self_check")}}
