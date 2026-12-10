"""In-process function calling: the provider is a thin registry adapter."""

from __future__ import annotations

from typing import Any

from common.types import ToolResult
from tools import registry


class FunctionCallProvider:
    def openai_tools(self) -> list[dict[str, Any]]:
        return registry.get_specs()

    async def call(self, tool_name: str, args: dict[str, Any]) -> ToolResult:
        return registry.dispatch(tool_name, args)
