"""A small ReAct loop.

``ToolProvider`` is the seam: the loop does not know whether a tool lives in
this process (function call), behind a subprocess CLI, or behind an MCP stdio
server.  It only asks for OpenAI tool schemas and calls a name with JSON args.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from datetime import datetime
from typing import Any, Awaitable, Callable, Protocol

from common.llm_client import ChatResult
from common.trajectory import Step, Trajectory
from tools import messages

ChatFn = Callable[[list[dict[str, Any]], list[dict[str, Any]] | None], ChatResult]
EmitFn = Callable[[dict[str, Any]], None]


class ToolProvider(Protocol):
    def openai_tools(self) -> list[dict[str, Any]]:
        ...

    async def call(self, tool_name: str, args: dict[str, Any]) -> Any:
        ...


def _emit(emit: EmitFn | None, event: dict[str, Any]) -> None:
    if emit is None:
        return
    try:
        emit(event)
    except Exception:
        # A dead SSE client must not kill the agent.
        pass


def _system_prompt(max_steps: int) -> str:
    now = datetime.now()
    weekday = "一二三四五六日"[now.weekday()]
    return (
        f"你是 week09 的工具调用助手。今天是 {now:%Y-%m-%d}（星期{weekday}）。\n"
        f"你最多有 {max_steps} 轮工具调用。\n"
        "规则：\n"
        "1. 算术、单位换算、日期计算、文本统计、股票/新闻/天气，必须先调用工具，不要凭记忆。\n"
        "2. 工具返回失败时，先读错误信息：能改参数就改，不能改就如实说明。\n"
        "3. 最终回答用中文，给出关键数字、单位和来源；不要编造数据。\n"
        "4. 不要向用户展示工具调用的 JSON；只给结论和必要依据。"
    )


def _parse_tool_call(call: dict[str, Any], index: int) -> tuple[str, dict[str, Any], str, str | None]:
    """Return (name, args, raw_arguments, error)."""
    if not isinstance(call, dict):
        return "", {}, str(call), "tool_call 不是对象"
    fn = call.get("function") or {}
    name = str(fn.get("name") or call.get("name") or "")
    raw = fn.get("arguments", call.get("arguments", ""))
    if isinstance(raw, dict):
        return name, raw, json.dumps(raw, ensure_ascii=False), None
    raw_text = str(raw or "")
    if not raw_text.strip():
        return name, {}, raw_text, None
    try:
        args = json.loads(raw_text)
    except ValueError as exc:
        return name, {}, raw_text, f"参数不是合法 JSON：{exc}"
    if not isinstance(args, dict):
        return name, {}, raw_text, "参数必须是 JSON 对象"
    return name, args, raw_text, None


async def run_agent(
    question: str,
    provider: ToolProvider,
    *,
    max_steps: int = 8,
    emit: EmitFn | None = None,
    chat_fn: ChatFn | None = None,
    mode: str = "function_call",
) -> Trajectory:
    """Run one question through the ReAct loop."""
    if max_steps < 1:
        raise ValueError("max_steps 必须 >= 1")
    if chat_fn is None:
        from common.llm_client import LLMClient

        client = LLMClient.from_env()
        chat_fn = lambda msgs, tools: client.chat(msgs, tools=tools)  # noqa: E731

    started = time.perf_counter()
    now_iso = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    trajectory = Trajectory(question=question, mode=mode, as_of=now_iso)
    messages_list: list[dict[str, Any]] = [
        {"role": "system", "content": _system_prompt(max_steps)},
        {"role": "user", "content": question},
    ]
    tools = provider.openai_tools()
    _emit(emit, {"type": "start", "question": question, "mode": mode, "max_steps": max_steps})

    for step_no in range(1, max_steps + 1):
        try:
            result = chat_fn(messages_list, tools)
        except Exception as exc:  # noqa: BLE001 - a model outage becomes a trace
            trajectory.finish_reason = "error"
            trajectory.final_answer = f"模型调用失败：{type(exc).__name__}: {exc}"
            trajectory.total_ms = int((time.perf_counter() - started) * 1000)
            _emit(emit, {"type": "error", "message": trajectory.final_answer})
            return trajectory

        for key, value in result.usage.items():
            trajectory.total_tokens[key] = trajectory.total_tokens.get(key, 0) + int(value)
        thought = result.content or ""

        if not result.tool_calls:
            trajectory.final_answer = thought.strip() or "（模型没有返回文本）"
            trajectory.finish_reason = "stop"
            trajectory.total_ms = int((time.perf_counter() - started) * 1000)
            _emit(emit, {"type": "final", "answer": trajectory.final_answer, "steps": len(trajectory.steps)})
            return trajectory

        normalized_calls = []
        for index, call in enumerate(result.tool_calls):
            if isinstance(call, dict):
                normalized_calls.append(call)
            else:
                normalized_calls.append(
                    {
                        "id": f"call_{step_no}_{index}",
                        "type": "function",
                        "function": {"name": "", "arguments": "{}"},
                    }
                )
        messages_list.append(
            {
                "role": "assistant",
                "content": thought,
                "tool_calls": normalized_calls,
            }
        )

        for index, call in enumerate(normalized_calls):
            name, args, raw_args, parse_error = _parse_tool_call(call, index)
            call_id = str(call.get("id") or f"call_{step_no}_{index}")
            if parse_error:
                observation = messages.param_block(
                    "tool_call",
                    "arguments",
                    "合法 JSON 对象",
                    raw_args,
                    '{"expression": "2+2"}',
                )
                tool_result = None
                ok = False
                error_type = "invalid_args"
            else:
                try:
                    tool_result = await provider.call(name, args)
                except Exception as exc:  # noqa: BLE001 - provider failure is an observation
                    tool_result = None
                    observation = messages.fail_block(
                        "工具调用",
                        f"{type(exc).__name__}: {exc}",
                        next_steps=["检查 transport 是否启动", "重试一次"],
                    )
                    ok = False
                    error_type = "exec_error"
                else:
                    ok = bool(getattr(tool_result, "ok", False))
                    observation = str(getattr(tool_result, "content", tool_result))
                    error_type = getattr(tool_result, "error_type", None)

            step = Step(
                step=step_no,
                thought=thought,
                tool=name,
                args=args,
                raw_args=raw_args,
                observation=observation,
                ok=ok,
                error_type=error_type,
                latency_ms=int(getattr(tool_result, "latency_ms", 0) or 0),
                tokens={
                    "prompt": int(result.usage.get("prompt", 0)),
                    "completion": int(result.usage.get("completion", 0)),
                    "total": int(result.usage.get("total", 0)),
                },
            )
            trajectory.steps.append(step)
            messages_list.append(
                {"role": "tool", "tool_call_id": call_id, "content": observation}
            )
            _emit(emit, {"type": "step", **asdict(step)})

    trajectory.finish_reason = "max_steps"
    messages_list.append(
        {
            "role": "user",
            "content": (
                "已达到工具调用上限。不要再调用工具；请只根据上面的工具结果给出最终答案。"
                "如果信息不足，直接说明缺什么。"
            ),
        }
    )
    try:
        summary = chat_fn(messages_list, None)
    except Exception as exc:  # noqa: BLE001
        trajectory.final_answer = f"已达到最大步数，且总结失败：{type(exc).__name__}: {exc}"
    else:
        for key, value in summary.usage.items():
            trajectory.total_tokens[key] = trajectory.total_tokens.get(key, 0) + int(value)
        trajectory.final_answer = summary.content.strip() or "已达到最大步数，模型没有返回总结。"
    trajectory.total_ms = int((time.perf_counter() - started) * 1000)
    _emit(emit, {"type": "final", "answer": trajectory.final_answer, "steps": len(trajectory.steps)})
    return trajectory
