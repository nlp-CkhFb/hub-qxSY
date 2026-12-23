"""离线自测：工具循环 + 技能加载（替换联网工具）。"""

import sys

import tools
from agent import run_agent
from llm import MockBackend


def fake_web_search(query, count=5):
    return tools.ok(
        "1. 示例标题\n   https://example.com/a\n   示例摘要\n"
        "2. 第二个结果\n   https://example.org/b\n   第二段摘要"
    )


def fake_fetch_page(url, max_chars=2000):
    return tools.ok(f"这是 {url} 的正文内容。" * 10)


CASES = [
    ("DeepSeek 最近有什么消息", ["web_search"], "https://example.com"),
    ("帮我算 12*8", ["calculator"], "96"),
    ("现在几点", ["get_datetime"], "星期"),
    ("什么是 RAG", ["search_notes"], "RAG"),
    ("查一下 DeepSeek 的详细介绍", ["web_search", "fetch_page"], "网页摘录"),
]


def main():
    orig_ws = tools.TOOLS["web_search"]["fn"]
    orig_fp = tools.TOOLS["fetch_page"]["fn"]
    tools.TOOLS["web_search"]["fn"] = fake_web_search
    tools.TOOLS["fetch_page"]["fn"] = fake_fetch_page
    failed = 0
    total = 0
    try:
        for q, want_tools, want_text in CASES:
            total += 1
            traj = run_agent(q, MockBackend(), trace=False)
            got = [s["tool"] for s in traj["steps"]]
            ok = got == want_tools and want_text in traj["answer"]
            failed += not ok
            print(f"{'PASS' if ok else 'FAIL'}  {q}")
            if not ok:
                print(f"      tools={got} 期望={want_tools}")
                print(f"      answer={traj['answer'][:120]!r}")

        q = "帮我调研一下 AI Agent 的发展趋势，写一份简报"
        total += 1
        traj = run_agent(q, MockBackend(), trace=False)
        got = [s["tool"] for s in traj["steps"]]
        ok = (got == ["web_search", "web_search", "fetch_page", "fetch_page", "read_skill_file"]
              and traj["skills"]["matched"] == ["research_brief"]
              and traj["self_check"]["ok"]
              and "调研简报" in traj["answer"])
        failed += not ok
        print(f"{'PASS' if ok else 'FAIL'}  {q}")
        if not ok:
            print(f"      tools={got} matched={traj['skills']['matched']} "
                  f"self_check={traj.get('self_check')}")
    finally:
        tools.TOOLS["web_search"]["fn"] = orig_ws
        tools.TOOLS["fetch_page"]["fn"] = orig_fp

    print(f"\n{total - failed}/{total} 通过")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
