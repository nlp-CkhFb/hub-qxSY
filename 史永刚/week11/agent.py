"""联网搜索 Agent + 技能加载（week11 作业）。"""

import argparse
import importlib.util
import json
import time
from datetime import datetime
from pathlib import Path

from llm import MockBackend
from skills import registry as skill_registry
from tools import call, schemas

ROOT = Path(__file__).resolve().parent

SYSTEM = """你是一个可以使用工具的助手。今天是 {today}。

可用工具：
- web_search：联网搜索，返回标题、URL、摘要
- fetch_page：抓取网页正文
- calculator：数学计算
- get_datetime：当前时间
- search_notes：检索本地课程笔记
- read_skill_file：按需读取技能目录下的参考文件

规则：
1. 需要最新信息、外部事实时先 web_search；摘要不够再 fetch_page。
2. 回答必须带上来源 URL，不要编造搜索结果。
3. 工具失败时如实说明原因。
4. 最多 {max_steps} 步。
5. 如果系统提供了【技能正文】，必须按技能正文的步骤、输出格式和红线执行。"""


def skill_layer(question):
    index = skill_registry.index_block()
    names = skill_registry.match(question)
    bodies = [f"【技能正文：{n}】\n{skill_registry.load(n)}" for n in names]
    block = index + ("\n\n" + "\n\n".join(bodies) if bodies else "")
    meta = {
        "matched": names,
        "index_tokens_est": skill_registry.estimate_tokens(index),
        "body_tokens_est": {n: skill_registry.estimate_tokens(skill_registry.load(n))
                            for n in names},
    }
    return block, meta


def self_check(traj):
    path = ROOT / "skills" / "research_brief" / "scripts" / "check_brief.py"
    if not path.exists():
        return None
    spec = importlib.util.spec_from_file_location("check_brief", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.check_trajectory(traj)


def run_agent(question, backend=None, max_steps=8, trace=True, check=True):
    backend = backend or MockBackend()
    if hasattr(backend, "reset"):
        backend.reset()

    block, skill_meta = skill_layer(question)
    if trace:
        body = ", ".join(f"{k}={v}" for k, v in skill_meta["body_tokens_est"].items()) or "-"
        print(f"[skills] 索引 {skill_meta['index_tokens_est']} tok(est) | "
              f"命中 {skill_meta['matched'] or '无'} | 正文 {body}")

    messages = [
        {"role": "system", "content": SYSTEM.format(
            today=datetime.now().strftime("%Y-%m-%d"), max_steps=max_steps) + "\n\n" + block},
        {"role": "user", "content": question},
    ]
    tools = schemas()
    steps = []

    for _ in range(max_steps):
        res = backend.chat(messages, tools)
        if not res.tool_calls:
            return _finish(question, backend, res.content, steps, skill_meta, check)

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
    traj = _finish(question, backend, res.content, steps, skill_meta, check)
    traj["forced_summary"] = True
    return traj


def _finish(question, backend, answer, steps, skill_meta, check):
    traj = {
        "question": question,
        "backend": backend.name,
        "answer": (answer or "").strip(),
        "steps": steps,
        "step_count": len(steps),
        "error_count": sum(not s["ok"] for s in steps),
        "skills": skill_meta,
    }
    if check and "research_brief" in skill_meta["matched"]:
        traj["self_check"] = self_check(traj)
    return traj


def main():
    ap = argparse.ArgumentParser(description="联网搜索 Agent + 技能（week11 作业）")
    ap.add_argument("question", help="要问的问题")
    ap.add_argument("--max-steps", type=int, default=8)
    ap.add_argument("--json", action="store_true", help="只输出轨迹 JSON")
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--save", default="", help="保存轨迹 JSON")
    ap.add_argument("--no-check", action="store_true", help="命中技能后不做简报自检")
    args = ap.parse_args()

    if not args.json:
        print("[backend] mock（离线 mock，工具真实联网）")
    traj = run_agent(args.question, max_steps=args.max_steps,
                     trace=not (args.quiet or args.json), check=not args.no_check)
    if args.save:
        Path(args.save).parent.mkdir(parents=True, exist_ok=True)
        Path(args.save).write_text(json.dumps(traj, ensure_ascii=False, indent=2), encoding="utf-8")
        if not args.json:
            print(f"[saved] {args.save}")
    if args.json:
        print(json.dumps(traj, ensure_ascii=False, indent=2))
    else:
        print(f"\n[answer] {traj['answer']}")
        print(f"[stats] {traj['step_count']} 步 / 失败 {traj['error_count']} 次")
        if traj.get("self_check"):
            print(f"[self-check] {'PASS' if traj['self_check']['ok'] else 'FAIL'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
