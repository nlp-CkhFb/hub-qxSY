"""离线自测：不依赖 API Key，直接跑 mock 后端。"""

import sys

from agent import run_agent
from llm import MockBackend

CASES = [
    ("帮我算一下 (128*3+56)/4", ["calculator"], "110"),
    ("现在几点？", ["get_datetime"], "星期"),
    ("什么是 ReAct？", ["search_notes"], "ReAct"),
    ("记一下：周五交 week9 作业", ["todo"], "week9"),
    ("读一下 sample.txt", ["read_text_file"], "ReAct"),
    ("先查一下 LoRA，再算 12*8", ["search_notes", "calculator"], "96"),
]


def main():
    failed = 0
    for q, want_tools, want_text in CASES:
        traj = run_agent(q, MockBackend(), trace=False)
        got = [s["tool"] for s in traj["steps"]]
        ok = got == want_tools and want_text in traj["answer"]
        failed += not ok
        print(f"{'PASS' if ok else 'FAIL'}  {q}")
        print(f"      tools={got}  answer={traj['answer'][:80]!r}")
        if not ok:
            print(f"      期望 tools={want_tools}，答案含 {want_text!r}")

    traj = run_agent("列出待办", MockBackend(), trace=False)
    ok = "week9" in traj["answer"]
    failed += not ok
    print(f"{'PASS' if ok else 'FAIL'}  列出待办（状态延续）")

    print(f"\n{len(CASES) + 1 - failed}/{len(CASES) + 1} 通过")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
