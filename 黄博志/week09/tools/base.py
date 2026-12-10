"""The single source of truth for a tool.

A :class:`ToolSpec` describes one callable tool once.  The registry derives the
OpenAI function schema and the CLI subcommand from this description, so adding a
tool does not mean editing three adapters.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from common.types import ToolResult


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]
    handler: Callable[..., ToolResult]
    cli_name: str
    cli_help: str = ""
    # Network tools are skipped in mock mode when no fixture matches; local
    # tools keep working because they are deterministic.
    network: bool = False
    tags: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if self.parameters.get("type") != "object":
            raise ValueError(f"{self.name}: parameters must be an object schema")
        if not isinstance(self.parameters.get("properties"), dict):
            raise ValueError(f"{self.name}: parameters.properties must be a dict")
        if not self.cli_name or " " in self.cli_name:
            raise ValueError(f"{self.name}: invalid cli_name {self.cli_name!r}")

    @property
    def properties(self) -> dict[str, dict[str, Any]]:
        return self.parameters["properties"]

    @property
    def required(self) -> list[str]:
        return list(self.parameters.get("required", []))

    def openai_schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }

    def cli_usage(self) -> str:
        """A compact usage string used in the CLI tool description."""
        parts = [self.cli_name]
        for name, schema in self.properties.items():
            flag = "--" + name.replace("_", "-")
            typ = schema.get("type", "string")
            if "enum" in schema:
                value = "{" + ",".join(str(x) for x in schema["enum"]) + "}"
            elif typ == "integer":
                value = "<int>"
            elif typ == "number":
                value = "<number>"
            elif typ == "boolean":
                value = ""
            elif typ == "array":
                value = "<json-array>"
            else:
                value = "<str>"
            piece = f"{flag} {value}".strip()
            if name not in self.required:
                piece = f"[{piece}]"
            parts.append(piece)
        return " ".join(parts)


def make_object_schema(
    properties: dict[str, dict[str, Any]],
    required: list[str] | None = None,
) -> dict[str, Any]:
    """Build a JSON Schema object with ``additionalProperties=False``."""
    return {
        "type": "object",
        "properties": properties,
        "required": required or [],
        "additionalProperties": False,
    }
