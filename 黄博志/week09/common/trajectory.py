"""Trace types shared by the harness, CLI, and evaluator."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Step:
    step: int
    thought: str
    tool: str
    args: dict[str, Any]
    raw_args: str
    observation: str
    ok: bool
    error_type: str | None = None
    latency_ms: int = 0
    tokens: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "thought": self.thought,
            "tool": self.tool,
            "args": self.args,
            "raw_args": self.raw_args,
            "observation": self.observation,
            "ok": self.ok,
            "error_type": self.error_type,
            "latency_ms": self.latency_ms,
            "tokens": self.tokens,
        }


@dataclass
class Trajectory:
    question: str
    mode: str
    steps: list[Step] = field(default_factory=list)
    final_answer: str = ""
    total_ms: int = 0
    total_tokens: dict[str, int] = field(
        default_factory=lambda: {
            "prompt": 0,
            "completion": 0,
            "total": 0,
            "cached": 0,
        }
    )
    finish_reason: str = "stop"
    as_of: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "question": self.question,
            "mode": self.mode,
            "steps": [step.to_dict() for step in self.steps],
            "final_answer": self.final_answer,
            "total_ms": self.total_ms,
            "total_tokens": self.total_tokens,
            "finish_reason": self.finish_reason,
            "as_of": self.as_of,
        }
