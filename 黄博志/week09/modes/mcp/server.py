"""MCP stdio server: expose the same registry as MCP tools."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mcp.server.mcpserver import MCPServer  # noqa: E402

from tools import registry  # noqa: E402

mcp = MCPServer(
    "week09-tools",
    description="week09 计算器、单位换算、日期、文本、股票、新闻、天气工具。",
)


def _handle(name: str, kwargs: dict) -> str:
    args = {key: value for key, value in kwargs.items() if value is not None}
    result = registry.dispatch(name, args)
    # A string (not structured output) keeps ok/error_type/content together and
    # avoids the MCP SDK silently flattening a failure into a generic error.
    return json.dumps(result.to_dict(), ensure_ascii=False)


def _make_handler(spec):
    params = []
    for name, schema in spec.properties.items():
        kind = schema.get("type", "string")
        annotation = {"integer": "int", "number": "float", "boolean": "bool", "array": "list", "object": "dict"}.get(
            kind, "str"
        )
        if name in spec.required:
            params.append(f"{name}: {annotation}")
        else:
            params.append(f"{name}: {annotation} = None")
    source = (
        f"def {spec.name}({', '.join(params)}) -> str:\n"
        f"    return _handle({spec.name!r}, locals())\n"
    )
    namespace = {"_handle": _handle}
    exec(source, namespace)  # noqa: S102 - names come from ToolSpec, not user input
    handler = namespace[spec.name]
    handler.__doc__ = spec.description
    return handler


for _spec in registry.ALL_SPECS:
    mcp.add_tool(_make_handler(_spec), name=_spec.name, description=_spec.description, structured_output=False)


if __name__ == "__main__":
    mcp.run(transport="stdio")
