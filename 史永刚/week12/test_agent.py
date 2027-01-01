"""离线自测：工具循环、技能、subagent 派发与递归保护。"""

import sys

import tools
from agent import run_agent
from llm import ChatResult, MockBackend, ToolCall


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
    ("帮我调研一下 AI Agent 的发展趋势，写一份简报",
     ["web_search", "web_search", "fetch_page", "fetch_page", "read_skill_file"], "调研简报"),
]


class DispatchThenFinal:
    """只用来测试：子 agent 试图再派发时会被 harness 拦住。"""

    name = "stub"

    def reset(self):
        self.n = 0

    def chat(self, messages, tools=None):
        self.n += 1
        if self.n == 1:
            return ChatResult("", [ToolCall("t1", "dispatch_subagent", '{"task": "x"}')])
        return ChatResult("done", [])


def main():
    orig_ws = tools.TOOLS["web_search"]["fn"]
    orig_fp = tools.TOOLS["fetch_page"]["fn"]
    tools.TOOLS["web_search"]["fn"] = fake_web_search
    tools.TOOLS["fetch_page"]["fn"] = fake_fetch_page
    failed, total = 0, 0
    try:
        for q, want_tools, want_text in CASES:
            total += 1
            traj = run_agent(q, MockBackend(), trace=False)
            got = [s["tool"] for s in traj["steps"]]
            ok = got == want_tools and want_text in traj["answer"]
            if q.startswith("帮我调研"):
                ok = ok and traj["skills"]["matched"] == ["research_brief"] and traj["self_check"]["ok"]
            failed += not ok
            print(f"{'PASS' if ok else 'FAIL'}  {q}")
            if not ok:
                print(f"      tools={got} 期望={want_tools}")

        total += 1
        q = "分别查一下 RAG 和 AI Agent 的发展趋势，给出对比结论"
        traj = run_agent(q, MockBackend(), trace=False)
        got = [s["tool"] for s in traj["steps"]]
        children = [s.get("data", {}) for s in traj["steps"]]
        ok = (got == ["dispatch_subagent", "dispatch_subagent"]
              and "RAG" in traj["answer"] and "AI Agent" in traj["answer"]
              and all(c.get("skills", {}).get("matched") == ["research_brief"] for c in children)
              and all(c.get("self_check", {}).get("ok") for c in children)
              and all("dispatch_subagent" not in [x["tool"] for x in c.get("steps", [])]
                      for c in children))
        failed += not ok
        print(f"{'PASS' if ok else 'FAIL'}  {q}")
        if not ok:
            print(f"      tools={got}")

        total += 1
        traj = run_agent("测试递归保护", DispatchThenFinal(), allow_subagent=False, trace=False)
        ok = (traj["answer"] == "done"
              and traj["error_count"] == 1
              and traj["steps"][0]["error_type"] == "not_allowed")
        failed += not ok
        print(f"{'PASS' if ok else 'FAIL'}  子 agent 不能继续派发（递归保护）")
    finally:
        tools.TOOLS["web_search"]["fn"] = orig_ws
        tools.TOOLS["fetch_page"]["fn"] = orig_fp

    print(f"\n{total - failed}/{total} 通过")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
