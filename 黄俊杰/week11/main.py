"""week11 作业入口：用课程 react.py + skills/registry.py 加载 weekly_homework。"""

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import llm_client
from harness.react import run_agent
from skills import registry
from tools.provider import HomeworkProvider

SYSTEM = """你是作业提交前的自检助手，可以使用 list_files / read_file / git_status 三个工具。
先按技能给出的步骤检查目录、README、结果文件和 git 状态；
没有检查到的项直接写“未检查”，不要编造。"""


def make_printer():
    started = time.perf_counter()

    def emit(event):
        etype = event.get("type")
        if etype == "start":
            print(f"[工具] {', '.join(event['tools'])}")
        elif etype == "tool_start":
            print(f"[step {event['step']}] {event['tool']} "
                  f"{json.dumps(event.get('args') or {}, ensure_ascii=False)}")
        elif etype == "step":
            s = event["step"]
            flag = "OK " if s["ok"] else f"ERR({s['error_type']})"
            print(f"          {flag}  {(s['observation'] or '')[:160]}")
        elif etype == "final":
            t = event["trajectory"]
            print(f"\n[answer]\n{t['final_answer']}")
            print(f"[stats] {t['step_count']} 步 / 失败 {t['error_count']} 次 / "
                  f"{t['total_ms']}ms / 墙钟 {int((time.perf_counter() - started) * 1000)}ms")

    return emit


def main():
    ap = argparse.ArgumentParser(description="week11 weekly_homework harness")
    ap.add_argument("question", nargs="?", default="提交前自检")
    ap.add_argument("--target", default="黄俊杰/week11")
    ap.add_argument("--backend", choices=["auto", "api", "mock"], default="auto")
    ap.add_argument("--max-steps", type=int, default=6)
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--save", default="")
    args = ap.parse_args()

    hits = registry.match(args.question)
    skill = registry.load(hits[0]) if hits else ""
    print(f"[skills] {len(registry.list_skills())} 个 | 命中 {hits or '无'}")
    if skill:
        print(f"[skill] {hits[0]} 正文 {len(skill)} 字")

    use_mock = args.backend == "mock" or (args.backend == "auto" and not llm_client.has_key())
    if use_mock:
        llm_client.configure_mock(args.target)
    elif not llm_client.has_key():
        print("[配置错误] 需要 LLM_API_KEY（或 DEEPSEEK_API_KEY）")
        return 2

    system = SYSTEM + (f"\n\n【已加载技能：{hits[0]}】\n{skill}" if skill else "")
    provider = HomeworkProvider()
    traj = asyncio.run(run_agent(
        args.question, provider, max_steps=args.max_steps,
        emit=(lambda _e: None) if args.json else make_printer(),
        skills_index=registry.index_block(), system_prompt=system,
    ))

    result = traj.to_dict()
    result["skill"] = hits[0] if skill else None
    if args.save:
        Path(args.save).parent.mkdir(parents=True, exist_ok=True)
        Path(args.save).write_text(json.dumps(result, ensure_ascii=False, indent=2),
                                   encoding="utf-8")
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
