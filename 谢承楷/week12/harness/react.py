"""
通用 ReAct 循环引擎：同时驱动「主 Agent」与每一个后台「Subagent」。

特性：
1. 支持带上下文的多轮会话 `history`（主 Agent 可连续追问），也支持白纸初始上下文（Subagent）；
2. 实时发出精细颗粒度事件（`llm_start` / `tool_call` / `tool_result` / `intervention` / `final_answer`），
   供 Web 轨迹看板毫秒级回放主从泳道；
3. 支持 `completion_guard` 门禁：当主 Agent 还有运行中的后台 Subagent 尚未回收时拦截提前结案；
4. 触及步数上限时执行 `tools=None` 强制收口，保证不报错、有结论。
"""

from __future__ import annotations

import json
import time
from typing import Callable

from common import llm_client


def _parse_args(raw) -> tuple[dict | None, str | None]:
    if isinstance(raw, dict):
        return raw, None
    try:
        obj = json.loads(raw or "{}")
        if isinstance(obj, dict):
            return obj, None
        return None, "工具参数必须是 JSON 对象"
    except json.JSONDecodeError as e:
        return None, f"工具参数 JSON 解析失败：{e}"


def _serialize_tool_calls(tcs: list) -> list[dict]:
    return [
        {
            "id": tc.id,
            "type": "function",
            "function": {
                "name": tc.function.name,
                "arguments": tc.function.arguments,
            },
        }
        for tc in tcs
    ]


def run_react_loop(
    *,
    agent_id: str,
    agent_label: str,
    system_prompt: str,
    messages_in: list[dict],
    tools_schema: list[dict],
    tool_executor: Callable[[str, dict], dict],
    max_steps: int = 8,
    max_tokens: int = 800,
    chat_fn: Callable = llm_client.chat,
    emit_event: Callable[[dict], None] | None = None,
    completion_guard: Callable[[int, list[dict]], str | None] | None = None,
) -> dict:
    """
    执行完整的多步 ReAct 推理与工具调用循环。

    Args:
        messages_in: 对话消息列表（不含 system，函数内部会复制到局部 messages 并在开头插入 system）。
        completion_guard: 当模型准备停止工具调用直接回答时触发；若返回纠偏字符串则继续下一轮。
    """
    t0 = time.perf_counter()
    messages = [{"role": "system", "content": system_prompt}] + list(messages_in)
    usage_total = {"prompt": 0, "completion": 0}
    tool_trace: list[dict] = []
    final_answer = ""
    finished_reason = "completed"
    steps_used = 0

    def emit(kind: str, **payload) -> None:
        if emit_event:
            emit_event({
                "agent_id": agent_id,
                "agent_label": agent_label,
                "type": kind,
                "ts_ms": int((time.perf_counter() - t0) * 1000),
                **payload,
            })

    emit("agent_start", max_steps=max_steps)

    for step in range(1, max_steps + 1):
        steps_used = step
        emit("llm_request", step=step)
        try:
            msg, usage = chat_fn(messages, tools=tools_schema or None, temperature=0.0, max_tokens=max_tokens)
        except Exception as e:
            finished_reason = "llm_error"
            final_answer = f"模型调用失败：{e}"
            emit("agent_error", step=step, error=str(e))
            break

        usage_total["prompt"] += usage.get("prompt", 0)
        usage_total["completion"] += usage.get("completion", 0)

        tcs = getattr(msg, "tool_calls", None) or []
        content = (getattr(msg, "content", None) or "").strip()

        if not tcs:
            if completion_guard and step < max_steps:
                guard_msg = completion_guard(step, tool_trace)
                if guard_msg:
                    emit("intervention", step=step, reason=guard_msg)
                    messages.append({"role": "assistant", "content": content or "准备结束。"})
                    messages.append({"role": "user", "content": guard_msg})
                    continue

            final_answer = content or "（模型未生成有效文字回复）"
            messages.append({"role": "assistant", "content": final_answer})
            emit("final_answer", step=step, answer=final_answer)
            break

        messages.append({
            "role": "assistant",
            "content": content,
            "tool_calls": _serialize_tool_calls(tcs),
        })
        if content:
            emit("llm_thought", step=step, text=content[:300])

        for tc in tcs:
            fn_name = tc.function.name
            args, err = _parse_args(tc.function.arguments)
            emit("tool_call", step=step, tool=fn_name, args=args if args is not None else tc.function.arguments)

            if err:
                result = {"ok": False, "content": err, "error_type": "invalid_args", "latency_ms": 0}
            else:
                result = tool_executor(fn_name, args or {})

            tool_trace.append({
                "step": step,
                "tool": fn_name,
                "args": args,
                "ok": result.get("ok", False),
                "latency_ms": result.get("latency_ms", 0),
                "content": result.get("content", ""),
            })
            emit(
                "tool_result",
                step=step,
                tool=fn_name,
                ok=result.get("ok", False),
                latency_ms=result.get("latency_ms", 0),
                preview=(result.get("content", "") or "")[:240],
                full_content=result.get("content", ""),
            )
            messages.append({
                "role": "tool",
                "tool_call_id": tc.id,
                "content": result.get("content", ""),
            })
    else:
        finished_reason = "forced_summary"
        emit("llm_request", step=max_steps + 1, forced=True)
        forced_msgs = messages + [
            {
                "role": "user",
                "content": "推理步数已达上限，请立即基于目前已有观测给出清晰总结（未核查之处请直说）。",
            }
        ]
        try:
            msg, usage = chat_fn(forced_msgs, tools=None, temperature=0.0, max_tokens=max_tokens)
            usage_total["prompt"] += usage.get("prompt", 0)
            usage_total["completion"] += usage.get("completion", 0)
            final_answer = (getattr(msg, "content", None) or "").strip() or "（步数已满且模型未生成总结）"
        except Exception as e:
            final_answer = f"强制收口调用失败：{e}"
        emit("final_answer", step=max_steps + 1, answer=final_answer, forced=True)

    elapsed_ms = int((time.perf_counter() - t0) * 1000)
    emit("agent_done", finished_reason=finished_reason, elapsed_ms=elapsed_ms, usage=usage_total)

    return {
        "agent_id": agent_id,
        "agent_label": agent_label,
        "finished_reason": finished_reason,
        "steps_used": steps_used,
        "elapsed_ms": elapsed_ms,
        "usage_total": usage_total,
        "tool_calls": tool_trace,
        "final_answer": final_answer,
    }
