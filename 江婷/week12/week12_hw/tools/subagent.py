"""
派发子代理（第 12 周作业 · 在 harness 中派发 subagent）。

一个工具，把子任务交给一个**独立的小循环**去跑，最后只把结论交回主 agent。
对照课件 P18 的六个问题，本文件逐一给出落点：

  1. 初始上下文：全新 messages，只有子角色说明 + task，不带主对话历史
  2. 生命周期  ：同步返回；emit 发 subagent_start / subagent_end（可改成后台通知）
  3. 预算与深度：max_steps 默认 3、上限 5；depth >= MAX_DEPTH 直接拒绝再派
  4. 工具与权限：只拿 registry.child_specs() 里的白名单，天然不含 dispatch_subagent
  5. 产出      ：content 只放最后一段结论，内部步骤只在 data 里留摘要供举证
  6. 隔离与传输：同进程、各自独立 messages / Trajectory；异常一律打包成标准错误

为什么不用 harness.react.run_agent 直接跑子代理：
  主循环的 SYSTEM_PROMPT 是固定的「医学数据助手」，而子代理需要明确的「只回结论」角色，
  且要强制空白上下文。这里复用同一个 llm_client 与 Step/Trajectory 结构，写一个 40 行的
  受限小循环，边界比套主循环更清楚。
"""

from __future__ import annotations

import json
import time
from typing import Callable

from common import llm_client
from common.trajectory import Step, Trajectory
from harness.react import MAX_DEPTH, SUBAGENT_TOOL, _forced_summary, active_emit

SUBAGENT_SYSTEM = """你是主 Agent 派出的子代理，角色：{role}。

工作规则：
1. 你只看到这次派发的任务说明，**没有**主对话历史；不要假设任何前文。
2. 只依据工具返回结果作答，每条带小数的数字/事实都要标出来源链接或出处。
3. 只能用白名单里的工具，**禁止**再派发子代理；查不到就如实说查不到，不要编造。
4. 最终只输出一段结论（结论 + 来源），不要复述你的思考过程或工具调用流水。
5. 最多 {max_steps} 步工具调用，优先用最少步骤解决。"""

Emit = Callable[[dict], None]
DEFAULT_MAX_STEPS = 3
HARD_MAX_STEPS = 5


class SubagentProvider:
    """子代理的工具视图：白名单由 registry 给出，是父工具集的真子集。"""

    name = "subagent"

    def openai_tools(self) -> list[dict]:
        from tools import registry  # 延迟 import，避免与 registry 顶层 import 形成循环
        return registry.child_specs()

    def call(self, tool_name: str, args: dict) -> dict:
        from tools import registry
        return registry.dispatch_child(tool_name, args)


def _err(content: str, error_type: str = "exec_error", latency_ms: int = 0) -> dict:
    return {"ok": False, "content": content, "error_type": error_type,
            "latency_ms": latency_ms, "data": None}


def dispatch_subagent(
    task: str,
    *,
    role: str = "资料核查员",
    max_steps: int = DEFAULT_MAX_STEPS,
    depth: int = 0,
) -> dict:
    """
    主 agent 调用的工具入口。返回统一的 {ok, content, error_type, latency_ms, data}。

    content 只含子代理的最后结论；data 里带 steps / tools / total_ms，供评测与报告举证。
    """
    started = time.perf_counter()
    emit = active_emit()

    def elapsed() -> int:
        return int((time.perf_counter() - started) * 1000)

    # 防线 1：深度上限。depth >= MAX_DEPTH（默认 1）时不允许再派。
    if depth >= MAX_DEPTH:
        return _err("已达最大嵌套深度（1 层），子代理不能再派发子代理", "depth_limit", elapsed())

    task = (task or "").strip()
    if not task:
        return _err("task 不能为空，请写清要子代理独立完成的具体任务", "exec_error", elapsed())

    try:
        max_steps = int(max_steps)
    except (TypeError, ValueError):
        return _err("max_steps 必须是整数", "exec_error", elapsed())
    max_steps = max(1, min(max_steps, HARD_MAX_STEPS))

    provider = SubagentProvider()
    tools = provider.openai_tools()
    # 双保险：即使 registry 配错，也不把派发工具露给子代理
    tools = [t for t in tools
             if t.get("function", {}).get("name", t.get("name")) != SUBAGENT_TOOL]

    messages = [
        {"role": "system", "content": SUBAGENT_SYSTEM.format(role=role, max_steps=max_steps)},
        {"role": "user", "content": task},
    ]
    traj = Trajectory(question=task, mode="subagent")
    emit({"type": "subagent_start", "depth": depth + 1, "role": role, "task": task,
          "tools": [t.get("function", {}).get("name", t.get("name")) for t in tools]})

    step_no = 0
    try:
        while step_no < max_steps:
            msg, usage = llm_client.chat(messages, tools=tools)
            tool_calls = getattr(msg, "tool_calls", None)
            if not tool_calls:
                traj.final_answer = (msg.content or "").strip()
                break

            messages.append({
                "role": "assistant",
                "content": msg.content or "",
                "tool_calls": [
                    {"id": tc.id, "type": "function",
                     "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
                    for tc in tool_calls
                ],
            })

            for tc in tool_calls:
                step_no += 1
                name = tc.function.name
                try:
                    args = json.loads(tc.function.arguments or "{}")
                except json.JSONDecodeError as e:
                    res = _err(f"参数不是合法 JSON：{e}", "exec_error", 0)
                else:
                    res = provider.call(name, args)

                emit({"type": "subagent_step", "depth": depth + 1, "step": step_no,
                      "tool": name, "args": args, "observation": res.get("content", ""),
                      "ok": bool(res.get("ok")), "error_type": res.get("error_type"),
                      "latency_ms": int(res.get("latency_ms") or 0)})
                traj.add(Step(step=step_no, thought=(msg.content or "").strip(),
                              tool=name, args=args, observation=res.get("content", ""),
                              ok=bool(res.get("ok")), error_type=res.get("error_type"),
                              latency_ms=int(res.get("latency_ms") or 0), tokens=usage))
                messages.append({"role": "tool", "tool_call_id": tc.id,
                                 "content": res.get("content", "")})

            if step_no >= max_steps:
                # 步数耗尽后给一次不带工具的收尾机会，避免白跑
                traj.final_answer = _forced_summary(messages, provider, step_no, max_steps)
                break

        if not traj.final_answer:
            traj.final_answer = "子代理未能产出结论（模型返回空正文）"

        traj.total_ms = elapsed()
        emit({"type": "subagent_end", "depth": depth + 1, "steps": traj.step_count,
              "latency_ms": traj.total_ms, "result": traj.final_answer})
        return {
            "ok": True,
            "content": traj.final_answer,   # 只交结论，不交子代理全部消息
            "error_type": None,
            "latency_ms": traj.total_ms,
            "data": {
                "role": role,
                "depth": depth + 1,
                "steps": traj.step_count,
                "tools": [t.get("function", {}).get("name") for t in tools],
                "error_count": traj.error_count,
                "total_ms": traj.total_ms,
            },
        }
    except Exception as e:
        # 兜底：子代理崩了也要变成标准错误回给主循环，不能打断父 agent
        msg = f"子代理执行异常：{type(e).__name__}: {e}"
        emit({"type": "subagent_end", "depth": depth + 1, "steps": step_no,
              "latency_ms": elapsed(), "result": msg})
        return _err(msg, "exec_error", elapsed())
