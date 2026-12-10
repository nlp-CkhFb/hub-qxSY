"""week09 作业：让大模型调用工具的 ReAct Agent（单文件）。

工具：calculator / get_datetime / text_stats
后端：
  - auto：有 LLM_API_KEY 时走 OpenAI 兼容 API，否则用离线 RuleLLM
  - api：强制真实模型（需要 LLM_API_KEY / LLM_BASE_URL / LLM_MODEL）
  - mock：离线规则后端，用于无 key 复现

用法：
  python agent.py "计算 (12.5 + 7.5) * 3"
  python agent.py "今天几号？再算 128*3+56"
  python agent.py "统计这句话的字符数：你好 world"
  python agent.py --backend api "计算 128*3+56"
"""

import argparse
import ast
import json
import math
import operator
import os
import re
import sys
import time
from datetime import datetime
from zoneinfo import ZoneInfo

import requests

SYSTEM = """你是一个工具调用助手。
可用工具：calculator（数学计算）、get_datetime（当前日期时间）、text_stats（字符统计）。
需要计算、日期或文本统计时先调用工具，不要凭记忆回答。
工具失败时如实说明原因，不要编造结果。最多 6 步。"""


# ---------------------------------------------------------------- 工具实现

def ok(content):
    return {"ok": True, "content": str(content), "error_type": None}


def err(content, error_type="exec_error"):
    return {"ok": False, "content": str(content), "error_type": error_type}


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


def text_stats(text):
    if not isinstance(text, str):
        return err("text 必须是字符串", "invalid_args")
    chars = len(text)
    chinese = len(re.findall(r"[\u4e00-\u9fff]", text))
    words = len(re.findall(r"[A-Za-z0-9_]+", text))
    lines = len(text.splitlines()) or 1
    return ok(f"字符 {chars}，中文 {chinese}，英文/数字词 {words}，行 {lines}")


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


tool("calculator", "计算数学表达式，支持 + - * / // % **、括号、sqrt/abs/round/min/max",
     {"type": "object", "properties": {"expression": {
         "type": "string", "description": "要计算的表达式，例如 (12.5+7.5)*3"}},
      "required": ["expression"]})(calculator)

tool("get_datetime", "获取当前日期、时间和星期",
     {"type": "object", "properties": {"timezone": {
         "type": "string", "description": "IANA 时区，默认 Asia/Shanghai"}}})(get_datetime)

tool("text_stats", "统计文本的字符数、中文字符数、英文/数字词数和行数",
     {"type": "object", "properties": {"text": {
         "type": "string", "description": "要统计的文本"}},
      "required": ["text"]})(text_stats)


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


# ---------------------------------------------------------------- 后端

class RuleLLM:
    """无 API key 时的离线后端：按问题规则规划工具调用，再把观察拼成回答。"""

    name = "mock"

    def __init__(self):
        self.plan = []
        self.idx = 0
        self.obs = []

    def reset(self):
        self.plan = []
        self.idx = 0
        self.obs = []

    def chat(self, messages, tools=None):
        q = next((m["content"] for m in messages if m["role"] == "user"), "")
        self.obs = [m.get("content", "") for m in messages if m["role"] == "tool"]
        if not self.plan:
            self.plan = _plan(q)
        if self.idx < len(self.plan):
            name, args = self.plan[self.idx]
            self.idx += 1
            return {"content": "", "tool_calls": [{
                "id": f"mock_{self.idx}", "type": "function",
                "function": {"name": name,
                             "arguments": json.dumps(args, ensure_ascii=False)}}]}
        if not self.obs:
            return {"content": "没有匹配到可调用工具；可以问计算、日期或字符统计。", "tool_calls": []}
        lines = []
        for raw in self.obs:
            try:
                lines.append(json.loads(raw).get("content", raw))
            except Exception:
                lines.append(raw)
        return {"content": "结果：\n" + "\n".join(lines), "tool_calls": []}


def _extract_expr(q):
    m = re.search(r"[-+]?\(?\d[\d\s.+\-*/%()]*", q)
    if not m:
        return ""
    expr = m.group(0).strip()
    return expr if re.search(r"[+\-*/%]", expr) else ""


def _extract_text(q):
    for sep in ("：", ":"):
        if sep in q:
            return q.split(sep, 1)[1].strip()
    m = re.search(r"[“\"](.+?)[”\"]", q)
    return m.group(1) if m else q


def _plan(q):
    plan = []
    if any(k in q for k in ("今天", "日期", "时间", "星期", "几号")):
        plan.append(("get_datetime", {}))
    if any(k in q for k in ("字符", "字数", "文本统计")):
        plan.append(("text_stats", {"text": _extract_text(q)}))
    expr = _extract_expr(q)
    if expr and (any(k in q for k in ("算", "计算", "等于", "多少")) or
                 re.search(r"\d\s*[-+*/%]\s*\d", q)):
        plan.append(("calculator", {"expression": expr}))
    return plan


class APIBackend:
    """OpenAI 兼容接口：DeepSeek、vLLM、网关均可。"""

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


# ---------------------------------------------------------------- ReAct 循环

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
                          "ok": out["ok"], "observation": out["content"],
                          "error_type": out.get("error_type")})
            if trace:
                flag = "OK " if out["ok"] else f"ERR({out['error_type']})"
                print(f"[step {len(steps)}] {fn['name']} "
                      f"{json.dumps(args, ensure_ascii=False)}")
                print(f"          {flag}  {out['content'][:160]}")

    messages.append({"role": "user", "content": "请根据上面的工具结果直接回答，不要再调用工具。"})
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
    ap = argparse.ArgumentParser(description="week09 工具调用 Agent")
    ap.add_argument("question", nargs="?", help="要问的问题")
    ap.add_argument("--backend", choices=["auto", "api", "mock"], default="auto")
    ap.add_argument("--max-steps", type=int, default=6)
    ap.add_argument("--json", action="store_true", help="只输出轨迹 JSON")
    ap.add_argument("--quiet", action="store_true", help="不打印每步")
    args = ap.parse_args()
    if not args.question:
        ap.error("请提供问题，例如：计算 (12.5+7.5)*3")

    try:
        backend = make_backend(args.backend)
    except Exception as e:
        print(f"后端初始化失败：{e}")
        return 1

    if not args.json:
        print(f"[backend] {backend.name}")
    traj = run(args.question, backend, args.max_steps, trace=not (args.quiet or args.json))
    if args.json:
        print(json.dumps(traj, ensure_ascii=False, indent=2))
    else:
        print(f"\n[answer] {traj['answer']}")
        print(f"[stats] {traj['step_count']} 步 / 失败 {traj['error_count']} 次 / "
              f"{traj['elapsed_ms']}ms")
    return 0


if __name__ == "__main__":
    sys.exit(main())
