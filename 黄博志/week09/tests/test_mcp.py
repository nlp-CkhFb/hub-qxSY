from __future__ import annotations

import asyncio

from modes.mcp.runner import McpProvider


def test_mcp_lists_and_calls_tools():
    async def go() -> None:
        provider = McpProvider()
        await provider.start()
        try:
            names = {tool["function"]["name"] for tool in provider.openai_tools()}
            assert "calculate" in names
            assert "get_weather" in names
            result = await provider.call("calculate", {"expression": "2+2"})
            assert result.ok
            assert "4" in result.content
        finally:
            await provider.close()

    asyncio.run(go())
