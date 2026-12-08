"""ReAct Agent：一个循环 + 工具调用 + 轨迹打印。"""

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

from llm import make_backend
from tools import call, schemas

ROOT = Path(__file__).resolve().parent

SYSTEM = """你是一个可以使用工具的助手。今天是 {today}。

可用工具：
- calculator：数学计算
- get_datetime：当前日期、时间、星期
- search_notes：检索本地课程笔记
- todo：管理待办（add/list/done/clear）
- read_text_file：读取 workspace 下的文本文件

规则：
1. 需要计算、时间、笔记内容、文件内容时，先调用工具，不要凭记忆回答。
2. 工具失败时如实说明原因，不要编造结果。
3. 一次只调用必要的工具；拿到结果后直接给出最终回答。
4. 最多 {max_steps} 步，能用一步解决就不要用两步。"""


def run_agent(question, backend, max_steps=6, trace=True):
    if hasattr(backend, "reset"):
        backend.reset()
    started = time.perf_counter()
    messages = [
        {"role": "system", "content": SYSTEM.format(
            today=datetime.now().strftime("%Y-%m-%d"), max_steps=max_steps)},
        {"role": "user", "content": question},
    ]
    tools = schemas()
    steps = []

    for step in range(1, max_steps + 1):
        res = backend.chat(messages, tools)
        if not res.tool_calls:
            return _finish(question, backend, res.content, steps, started)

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

            messages.append({"role": "tool", "tool_call_id": c.id,
                             "content": out["content"]})
            rec = {"step": len(steps) + 1, "tool": c.name, "args": args,
                   "ok": out.get("ok", False), "observation": out["content"],
                   "error_type": out.get("error_type"), "latency_ms": latency}
            steps.append(rec)

            if trace:
                flag = "OK " if rec["ok"] else f"ERR({rec['error_type']})"
                print(f"[step {rec['step']}] {c.name} {json.dumps(args, ensure_ascii=False)}")
                print(f"          {flag} {latency}ms  {out['content'][:160]}")

    messages.append({"role": "user",
                     "content": "请根据上面已经拿到的工具结果直接给出最终回答，不要再调用工具。"})
    res = backend.chat(messages, tools=None)
    return _finish(question, backend, res.content, steps, started, forced=True)


def _finish(question, backend, answer, steps, started, forced=False):
    return {
        "question": question,
        "backend": backend.name,
        "answer": (answer or "").strip(),
        "steps": steps,
        "step_count": len(steps),
        "error_count": sum(not s["ok"] for s in steps),
        "elapsed_ms": int((time.perf_counter() - started) * 1000),
        "forced_summary": forced,
    }


def main():
    ap = argparse.ArgumentParser(description="ReAct Agent（week9 作业）")
    ap.add_argument("question", nargs="?", help="要问的问题")
    ap.add_argument("--backend", choices=["auto", "mock", "openai"], default="auto")
    ap.add_argument("--max-steps", type=int, default=6)
    ap.add_argument("--json", action="store_true", help="只输出轨迹 JSON")
    ap.add_argument("--quiet", action="store_true", help="不打印每步")
    ap.add_argument("--save", default="", help="把轨迹保存为 JSON 文件")
    ap.add_argument("--interactive", "-i", action="store_true", help="进入交互模式")
    args = ap.parse_args()

    try:
        backend = make_backend(args.backend)
    except Exception as e:
        print(f"后端初始化失败：{e}")
        return 1
    if not args.json:
        print(f"[backend] {backend.name}" + ("（离线 mock）" if backend.name == "mock" else ""))

    def ask(q):
        try:
            traj = run_agent(q, backend, args.max_steps, trace=not (args.quiet or args.json))
        except Exception as e:
            print(f"调用失败：{type(e).__name__}: {e}")
            return None
        if args.json:
            print(json.dumps(traj, ensure_ascii=False, indent=2))
        else:
            print(f"\n[answer] {traj['answer']}")
            print(f"[stats] {traj['step_count']} 步 / 失败 {traj['error_count']} 次 / "
                  f"{traj['elapsed_ms']}ms")
        if args.save:
            Path(args.save).write_text(json.dumps(traj, ensure_ascii=False, indent=2),
                                       encoding="utf-8")
            print(f"[saved] {args.save}")
        return traj

    if args.interactive or not args.question:
        print("输入问题，空行或 exit 退出。")
        while True:
            try:
                q = input("> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not q or q.lower() in {"exit", "quit"}:
                break
            print()
            ask(q)
            print()
        return 0

    ask(args.question)
    return 0


if __name__ == "__main__":
    sys.exit(main())
