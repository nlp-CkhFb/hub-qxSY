from __future__ import annotations

import asyncio
import json

import pytest

from common.llm_client import ChatResult
from common.types import ToolResult
from harness.react import run_agent


def _call(name: str, args: dict, call_id: str) -> dict:
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)},
    }


class EchoProvider:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict]] = []

    def openai_tools(self) -> list[dict]:
        return [
            {
                "type": "function",
                "function": {
                    "name": "echo",
                    "description": "",
                    "parameters": {
                        "type": "object",
                        "properties": {"x": {"type": "string"}},
                        "required": ["x"],
                    },
                },
            }
        ]

    async def call(self, tool_name: str, args: dict) -> ToolResult:
        self.calls.append((tool_name, args))
        return ToolResult.success(f"echo:{args.get('x')}", data=args)


class BoomProvider(EchoProvider):
    async def call(self, tool_name: str, args: dict) -> ToolResult:
        raise RuntimeError("boom")


def test_multiple_tool_calls_are_backfilled_then_executed_in_order():
    provider = EchoProvider()
    seen: list[list[dict]] = []

    def chat(messages, tools):
        seen.append([dict(message) for message in messages])
        if len(seen) == 1:
            return ChatResult(
                content="think",
                tool_calls=[_call("echo", {"x": "a"}, "c1"), _call("echo", {"x": "b"}, "c2")],
                finish_reason="tool_calls",
            )
        return ChatResult(content="done")

    trajectory = asyncio.run(run_agent("q", provider, chat_fn=chat, max_steps=3))

    assert trajectory.final_answer == "done"
    assert [call[1]["x"] for call in provider.calls] == ["a", "b"]
    assert [step.tool for step in trajectory.steps] == ["echo", "echo"]

    second_request = seen[1]
    assert [message["role"] for message in second_request] == [
        "system",
        "user",
        "assistant",
        "tool",
        "tool",
    ]
    assert len(second_request[2]["tool_calls"]) == 2
    assert [message["tool_call_id"] for message in second_request[3:]] == ["c1", "c2"]


def test_invalid_json_arguments_become_invalid_args_observation():
    provider = EchoProvider()
    seen = 0

    def chat(messages, tools):
        nonlocal seen
        seen += 1
        if seen == 1:
            return ChatResult(
                content="",
                tool_calls=[
                    {
                        "id": "bad",
                        "type": "function",
                        "function": {"name": "echo", "arguments": "{not json"},
                    }
                ],
                finish_reason="tool_calls",
            )
        return ChatResult(content="recovered")

    trajectory = asyncio.run(run_agent("q", provider, chat_fn=chat, max_steps=3))
    assert provider.calls == []
    assert len(trajectory.steps) == 1
    assert trajectory.steps[0].error_type == "invalid_args"
    assert "JSON" in trajectory.steps[0].observation
    assert trajectory.final_answer == "recovered"


def test_provider_exception_becomes_exec_error_observation():
    provider = BoomProvider()

    def chat(messages, tools):
        if any(message["role"] == "tool" for message in messages):
            return ChatResult(content="recovered")
        return ChatResult(
            content="",
            tool_calls=[_call("echo", {"x": "a"}, "c1")],
            finish_reason="tool_calls",
        )

    trajectory = asyncio.run(run_agent("q", provider, chat_fn=chat, max_steps=3))
    assert trajectory.steps[0].error_type == "exec_error"
    assert "boom" in trajectory.steps[0].observation
    assert trajectory.final_answer == "recovered"


def test_max_steps_forces_a_tools_none_summary_call():
    provider = EchoProvider()
    calls: list[list[dict] | None] = []

    def chat(messages, tools):
        calls.append(tools)
        return ChatResult(
            content="still working",
            tool_calls=[_call("echo", {"x": "a"}, f"c{len(calls)}")],
            finish_reason="tool_calls",
        )

    trajectory = asyncio.run(run_agent("q", provider, chat_fn=chat, max_steps=2))
    assert len(calls) == 3
    assert calls[-1] is None
    assert trajectory.finish_reason == "max_steps"
    assert len(trajectory.steps) == 2


def test_no_tool_calls_returns_direct_answer():
    provider = EchoProvider()
    trajectory = asyncio.run(
        run_agent("q", provider, chat_fn=lambda messages, tools: ChatResult(content="hello"), max_steps=3)
    )
    assert trajectory.final_answer == "hello"
    assert trajectory.finish_reason == "stop"
    assert trajectory.steps == []


def test_max_steps_must_be_positive():
    with pytest.raises(ValueError):
        asyncio.run(
            run_agent(
                "q",
                EchoProvider(),
                chat_fn=lambda messages, tools: ChatResult(content="x"),
                max_steps=0,
            )
        )
