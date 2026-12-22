"""联网搜索 Agent：ReAct 循环 + 工具调用 + 轨迹。"""

import argparse
import json
import time
from datetime import datetime

from llm import MockBackend
from tools import call, schemas

SYSTEM = """你是一个可以使用工具的助手。今天是 {today}。

可用工具：
- web_search：联网搜索，返回标题、URL、摘要
- fetch_page：抓取网页正文
- calculator：数学计算
- get_datetime：当前时间
- search_notes：检索本地课程笔记

规则：
1. 需要最新信息、外部事实时先 web_search；摘要不够再 fetch_page。
2. 回答必须带上来源 URL，不要编造搜索结果。
3. 工具失败时如实说明原因。
4. 最多 {max_steps} 步。"""


def run_agent(question, backend=None, max_steps=6, trace=True):
    backend = backend or MockBackend()
    if hasattr(backend, "reset"):
        backend.reset()
    messages = [
        {"role": "system", "content": SYSTEM.format(
            today=datetime.now().strftime("%Y-%m-%d"), max_steps=max_steps)},
        {"role": "user", "content": question},
    ]
    tools = schemas()
    steps = []

    for _ in range(max_steps):
        res = backend.chat(messages, tools)
        if not res.tool_calls:
            return _finish(question, backend, res.content, steps)

        messages.append({
            "role": "assistant", "content": res.content,
            "tool_calls": [{"id": c.id, "type": "function",
                            "function": {"name": c.name, "arguments": c.arguments}}
                           for c in res.tool_calls],
        })

        for c in res.tool_calls:
            t0 = time.perf_counter()
            try:
                args = json.loads(c.arguments or "{}")
            except json.JSONDecodeError:
                args = {}
                out = {"ok": False, "content": "参数不是合法 JSON", "error_type": "parse_error"}
            else:
                out = call(c.name, args)
            latency = int((time.perf_counter() - t0) * 1000)

            messages.append({"role": "tool", "tool_call_id": c.id, "content": out["content"]})
            rec = {"step": len(steps) + 1, "tool": c.name, "args": args,
                   "ok": out.get("ok", False), "observation": out["content"],
                   "error_type": out.get("error_type"), "latency_ms": latency}
            steps.append(rec)
            if trace:
                flag = "OK " if rec["ok"] else f"ERR({rec['error_type']})"
                print(f"[step {rec['step']}] {c.name} {json.dumps(args, ensure_ascii=False)}")
                print(f"          {flag} {latency}ms  {out['content'][:160]}")

    messages.append({"role": "user",
                     "content": "请根据已经拿到的工具结果直接给出最终回答，不要再调用工具。"})
    res = backend.chat(messages, tools=None)
    traj = _finish(question, backend, res.content, steps)
    traj["forced_summary"] = True
    return traj


def _finish(question, backend, answer, steps):
    return {
        "question": question,
        "backend": backend.name,
        "answer": (answer or "").strip(),
        "steps": steps,
        "step_count": len(steps),
        "error_count": sum(not s["ok"] for s in steps),
    }


def main():
    ap = argparse.ArgumentParser(description="联网搜索 Agent（week10 作业）")
    ap.add_argument("question", help="要问的问题")
    ap.add_argument("--max-steps", type=int, default=6)
    ap.add_argument("--json", action="store_true", help="只输出轨迹 JSON")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    if not args.json:
        print("[backend] mock（离线 mock，工具真实联网）")
    traj = run_agent(args.question, max_steps=args.max_steps,
                     trace=not (args.quiet or args.json))
    if args.json:
        print(json.dumps(traj, ensure_ascii=False, indent=2))
    else:
        print(f"\n[answer] {traj['answer']}")
        print(f"[stats] {traj['step_count']} 步 / 失败 {traj['error_count']} 次")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
