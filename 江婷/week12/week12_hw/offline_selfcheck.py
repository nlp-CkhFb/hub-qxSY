"""
离线自检：不配 API Key、不联网，用假模型跑通「父 agent → 派发子代理 → 只回收结论」全链路。

为什么需要它：
  派发子代理最容易出错的不是模型能力，而是结构性约束——上下文有没有漏给子代理、
  深度有没有锁死、工具白名单有没有真收窄、父轨迹有没有混进子代理内部消息。
  这些约束用假模型反而比真模型更好测：轨迹完全确定，每次跑结果一样。

运行：
  python offline_selfcheck.py
"""

from __future__ import annotations

import asyncio
import copy
import json
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from common import llm_client  # noqa: E402
from harness import react  # noqa: E402
from modes.function_call.runner import FunctionCallProvider  # noqa: E402
from tools import registry  # noqa: E402
from tools import subagent  # noqa: E402

CHILD_CONCLUSION = "子代理结论：专病库建设需遵循国家数据标准（来源：https://example.org/spec）"
PARENT_ANSWER = "最终答案：按国家数据标准建设专病库（来源：https://example.org/spec）"
TASK_TEXT = "检索专病库建设规范要点，给出 3 条带链接的结论，查不到就如实说明"

CHECKS: list[tuple[str, bool, str]] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    CHECKS.append((name, bool(cond), detail))
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f"  — {detail}" if detail else ""))


def tc(call_id: str, name: str, args: dict):
    return SimpleNamespace(id=call_id, type="function",
                           function=SimpleNamespace(name=name,
                                                    arguments=json.dumps(args, ensure_ascii=False)))


def msg(content: str = "", tool_calls=None):
    return SimpleNamespace(content=content, tool_calls=tool_calls)


class FakeLLM:
    """按 messages 的 system 提示词区分父/子，按固定脚本产出 tool_calls。"""

    def __init__(self, *, fail_child_tool: bool = False):
        self.calls: list[dict] = []
        self.fail_child_tool = fail_child_tool

    def chat(self, messages, tools=None, temperature=0.0, timeout=None):
        # 必须深拷贝快照：子代理循环会继续 append 同一个 messages 列表
        self.calls.append({"messages": copy.deepcopy(messages), "tools": copy.deepcopy(tools or [])})
        is_child = "主 Agent 派出的子代理" in messages[0]["content"]
        usage = {"prompt": 100, "completion": 50}
        if not is_child:
            # 父：第 1 次派发，第 2 次收尾
            if len(self.calls) == 1:
                return msg("", [tc("call-parent-1", "dispatch_subagent",
                                   {"task": TASK_TEXT, "max_steps": 3})]), usage
            return msg(PARENT_ANSWER), usage

        child_calls = [c for c in self.calls if "主 Agent 派出的子代理" in c["messages"][0]["content"]]
        if len(child_calls) == 1:
            return msg("", [tc("call-child-1", "web_search", {"query": "专病库 建设规范"})]), usage
        if self.fail_child_tool:
            return msg("子代理结论：工具执行失败，未能核实（来源：无）"), usage
        return msg(CHILD_CONCLUSION), usage


def main() -> int:
    print("=== 第 12 周作业离线自检：在 harness 中派发 subagent ===\n")

    # ---- 1. 注册与权限边界 ----
    print("[1] 工具注册与权限白名单")
    specs = registry.get_python_schema()
    names = [s["function"]["name"] for s in specs]
    check("dispatch_subagent 已注册进统一 schema", "dispatch_subagent" in names, ", ".join(names))
    child_specs = registry.child_specs()
    child_names = [s["function"]["name"] for s in child_specs]
    check("子代理工具集是父集的真子集", set(child_names) < set(names), ", ".join(child_names))
    check("子代理看不到派发工具", "dispatch_subagent" not in child_names)
    denied = registry.dispatch_child("dispatch_subagent", {"task": "再派一层"})
    check("子代理越权调用被拒绝", (not denied["ok"]) and denied["error_type"] == "exec_error",
          denied["content"][:60])

    # ---- 2. 父子完整链路（假模型，零 Key） ----
    print("\n[2] 父子派发全链路")
    fake = FakeLLM()
    real_chat = llm_client.chat
    llm_client.chat = fake.chat
    events: list[dict] = []
    try:
        traj = asyncio.run(react.run_agent("专病库建设规范有哪些要点？",
                                           FunctionCallProvider(), max_steps=8,
                                           emit=events.append))
    finally:
        llm_client.chat = real_chat

    parent_steps = [s for s in traj.steps if s.tool == "dispatch_subagent"]
    check("父轨迹出现 1 次 dispatch_subagent", len(parent_steps) == 1, f"父轨迹 {traj.step_count} 步")
    check("父最终答案由父模型产出", traj.final_answer == PARENT_ANSWER)

    child_calls = [c for c in fake.calls if "主 Agent 派出的子代理" in c["messages"][0]["content"]]
    parent_calls = [c for c in fake.calls if "主 Agent 派出的子代理" not in c["messages"][0]["content"]]
    check("子代理调用独立发生（不是父循环自己跑）", len(child_calls) == 2 and len(parent_calls) == 2,
          f"父 {len(parent_calls)} 次 / 子 {len(child_calls)} 次")
    if child_calls:
        first_child = child_calls[0]
        check("子代理上下文为空白（只含 system + task）",
              len(first_child["messages"]) == 2 and first_child["messages"][1]["content"] == TASK_TEXT)
        child_tool_names = [t.get("function", {}).get("name") for t in first_child["tools"]]
        check("子代理实际拿到的工具不含派发工具",
              "dispatch_subagent" not in child_tool_names, ", ".join(child_tool_names))
        check("父对话历史未泄漏给子代理",
              all("专病库建设规范有哪些要点" not in str(m.get("content", ""))
                  for m in first_child["messages"]))

    if parent_steps:
        obs = parent_steps[0].observation
        check("父只收到子代理最后结论", obs == CHILD_CONCLUSION, obs[:80])
        check("父轨迹未混入子代理内部步骤", "call-child-1" not in json.dumps(traj.to_dict(), ensure_ascii=False))

    sub_events = [e for e in events if str(e.get("type", "")).startswith("subagent_")]
    check("派发生命周期事件完整",
          any(e.get("type") == "subagent_start" for e in sub_events)
          and any(e.get("type") == "subagent_end" for e in sub_events),
          f"{len(sub_events)} 条子代理事件")

    # ---- 3. 深度上限与步数上限 ----
    print("\n[3] 深度上限 / 步数上限 / 失败隔离")

    class NeverDispatchProvider:
        name = "never_dispatch"
        def openai_tools(self):
            return registry.get_python_schema()
        async def call(self, tool_name, args):
            return {"ok": False, "content": "不应被调用", "error_type": "exec_error", "latency_ms": 0}

    seen_tools: list[list[str]] = []

    def spy_chat(messages, tools=None, temperature=0.0, timeout=None):
        seen_tools.append([t.get("function", {}).get("name") for t in (tools or [])])
        return msg("（深度 1 不应调用工具）"), {"prompt": 1, "completion": 1}

    llm_client.chat = spy_chat
    try:
        asyncio.run(react.run_agent("测试深度", NeverDispatchProvider(), max_steps=4, depth=1))
    finally:
        llm_client.chat = real_chat
    check("depth >= MAX_DEPTH 时隐藏派发工具",
          seen_tools and all("dispatch_subagent" not in t for t in seen_tools),
          str(seen_tools[:1]))

    fake_depth = FakeLLM()
    llm_client.chat = fake_depth.chat
    try:
        deep = registry.dispatch("dispatch_subagent", {"task": TASK_TEXT, "depth": 3})
    finally:
        llm_client.chat = real_chat
    check("模型传 depth 无法越权（强制由 harness 注入 depth=0）",
          deep["ok"] and deep["data"]["depth"] == 1,
          f"实际派发层数={deep['data']['depth']}")

    fake_limited = FakeLLM()
    llm_client.chat = fake_limited.chat
    try:
        limited = subagent.dispatch_subagent(TASK_TEXT, max_steps=1)
    finally:
        llm_client.chat = real_chat
    check("子代理 max_steps 生效并带结论返回",
          limited["ok"] and limited["data"]["steps"] <= 1 and bool(limited["content"]),
          f"steps={limited['data']['steps']}")

    fake_fail = FakeLLM(fail_child_tool=True)
    orig_dispatch_child = registry.dispatch_child
    registry.dispatch_child = lambda name, args: {
        "ok": False, "content": "工具执行异常：模拟失败", "error_type": "exec_error", "latency_ms": 0}
    llm_client.chat = fake_fail.chat
    try:
        failed = subagent.dispatch_subagent(TASK_TEXT)
    finally:
        llm_client.chat = real_chat
        registry.dispatch_child = orig_dispatch_child
    check("子代理工具失败打包成标准结果，不崩主循环",
          failed["ok"] and failed["data"]["error_count"] == 1 and "未能核实" in failed["content"],
          f"error_count={failed['data']['error_count']} · {failed['content'][:60]}")

    check("轨迹可 JSON 序列化", bool(json.dumps(traj.to_dict(), ensure_ascii=False)))

    passed = sum(1 for _, ok, _ in CHECKS if ok)
    print(f"\n=== 结果：{passed}/{len(CHECKS)} 项通过 ===")
    return 0 if passed == len(CHECKS) else 1


if __name__ == "__main__":
    raise SystemExit(main())
