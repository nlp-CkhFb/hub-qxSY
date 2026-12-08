"""工具注册表与 5 个自定义工具。"""

import ast
import json
import operator
import re
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parent
WORKSPACE = ROOT / "workspace"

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


# ── 1. 计算器 ────────────────────────────────────────────────────────────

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
      {"type": "object", "properties": {"expression": {"type": "string",
       "description": "要计算的表达式，例如 (128*3+56)/4"}}, "required": ["expression"]})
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


# ── 2. 时间 ──────────────────────────────────────────────────────────────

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


# ── 3. 本地笔记检索 ──────────────────────────────────────────────────────

_STOP = {"什么", "怎么", "如何", "一下", "请问", "帮我", "解释", "搜索",
         "查一下", "概念", "笔记", "是", "的", "了", "吗", "呢", "和", "与"}


def _terms(query):
    terms = re.findall(r"[A-Za-z][A-Za-z0-9_\-]+", query)
    zh = re.sub(r"[^\u4e00-\u9fff]", "", query)
    terms += [zh[i:i + 2] for i in range(len(zh) - 1)]
    return [t for t in dict.fromkeys(terms) if t.lower() not in _STOP]


@tool("search_notes", "在本地课程笔记中检索概念、方法和关键词",
      {"type": "object", "properties": {"query": {"type": "string",
       "description": "要查的概念或问题"}}, "required": ["query"]})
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
    lines = []
    for score, n in scored[:3]:
        snippet = n["content"][:120].replace("\n", " ")
        lines.append(f"[{n['title']}]（score={score}）{snippet}")
    return ok("\n".join(lines))


# ── 4. 待办（有状态） ────────────────────────────────────────────────────

_TODOS = []


@tool("todo", "管理待办事项：add 添加、list 列出、done 完成、clear 清空",
      {"type": "object", "properties": {
          "action": {"type": "string", "enum": ["add", "list", "done", "clear"]},
          "item": {"type": "string", "description": "add 时的内容"},
          "id": {"type": "integer", "description": "done 时的编号"}},
       "required": ["action"]})
def todo(action, item="", id=None):
    if action == "add":
        if not item.strip():
            return err("item 不能为空")
        _TODOS.append({"id": len(_TODOS) + 1, "item": item.strip(), "done": False})
        return ok(f"已添加 #{_TODOS[-1]['id']}：{item.strip()}")
    if action == "list":
        if not _TODOS:
            return ok("待办为空。")
        return ok("\n".join(f"#{t['id']} [{'x' if t['done'] else ' '}] {t['item']}" for t in _TODOS))
    if action == "done":
        for t in _TODOS:
            if t["id"] == id:
                t["done"] = True
                return ok(f"已完成 #{id}：{t['item']}")
        return err(f"没有编号 {id}")
    if action == "clear":
        _TODOS.clear()
        return ok("已清空。")
    return err(f"未知 action：{action}")


# ── 5. 读文件（沙箱） ────────────────────────────────────────────────────

@tool("read_text_file", "读取 workspace 目录下的文本文件（不能越界）",
      {"type": "object", "properties": {"path": {"type": "string",
       "description": "相对 workspace 的路径，如 sample.txt"}}, "required": ["path"]})
def read_text_file(path):
    p = (WORKSPACE / path).resolve()
    if p != WORKSPACE and WORKSPACE not in p.parents:
        return err("路径越界：只能读 workspace 目录")
    if not p.is_file():
        return err(f"文件不存在：{path}")
    if p.stat().st_size > 20000:
        return err("文件超过 20KB")
    return ok(p.read_text(encoding="utf-8"))
