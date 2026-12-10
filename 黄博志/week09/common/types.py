"""Shared result types.

Every tool returns a :class:`ToolResult`.  The harness only needs two facts:
whether the call succeeded, and the text the model should read next.  The
additional fields are for traces and the evaluator, never for the model.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

# Four failure states are deliberate.  ``invalid_args`` is a caller mistake the
# model can repair; ``empty`` means the call worked but the world had no data;
# ``exec_error`` is an execution failure; ``timeout`` is a retryable wait.
ERROR_TYPES: tuple[str, ...] = ("invalid_args", "empty", "exec_error", "timeout")


@dataclass
class ToolResult:
    """A structured tool result.

    ``content`` is the prompt the model sees.  It must be self-contained:
    include units, time, source, and a concrete next step on failure.
    """

    ok: bool
    content: str
    error_type: str | None = None
    data: Any = None
    latency_ms: int = 0
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.ok:
            self.error_type = None
        elif self.error_type is None:
            self.error_type = "exec_error"
        if self.error_type is not None and self.error_type not in ERROR_TYPES:
            raise ValueError(f"unknown error_type: {self.error_type}")
        if self.latency_ms < 0:
            self.latency_ms = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "content": self.content,
            "error_type": self.error_type,
            "data": self.data,
            "latency_ms": self.latency_ms,
            "meta": self.meta,
        }

    @classmethod
    def success(
        cls,
        content: str,
        *,
        data: Any = None,
        latency_ms: int = 0,
        meta: dict[str, Any] | None = None,
    ) -> "ToolResult":
        return cls(
            ok=True,
            content=content,
            data=data,
            latency_ms=latency_ms,
            meta=meta or {},
        )

    @classmethod
    def failure(
        cls,
        content: str,
        error_type: str = "exec_error",
        *,
        data: Any = None,
        latency_ms: int = 0,
        meta: dict[str, Any] | None = None,
    ) -> "ToolResult":
        return cls(
            ok=False,
            content=content,
            error_type=error_type,
            data=data,
            latency_ms=latency_ms,
            meta=meta or {},
        )
