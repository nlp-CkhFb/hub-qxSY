"""Human-facing / machine-facing CLI for the same tools.

The agent calls this file through a subprocess.  A person can call it directly:

    python modes/cli/toolcli.py calc --expression "(12+8)*3"
    python modes/cli/toolcli.py quote --symbol 600519

Set ``TOOLCLI_JSON=1`` to get a ``ToolResult`` JSON envelope instead of prose.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools import registry  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="toolcli.py",
        description="week09 工具命令行：与 function call / MCP 共用同一套 registry。",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    for spec in registry.ALL_SPECS:
        sub = subparsers.add_parser(spec.cli_name, help=spec.cli_help or spec.description)
        sub.set_defaults(_spec=spec)
        for name, schema in spec.properties.items():
            flag = "--" + name.replace("_", "-")
            kind = schema.get("type", "string")
            kwargs: dict = {"dest": name, "help": schema.get("description", "")}
            if kind == "integer":
                kwargs["type"] = int
            elif kind == "number":
                kwargs["type"] = float
            elif kind == "boolean":
                kwargs["action"] = "store_true"
            else:
                kwargs["type"] = str
            if "enum" in schema:
                kwargs["choices"] = schema["enum"]
            if name not in spec.required:
                kwargs["default"] = None
            sub.add_argument(flag, **kwargs)
    return parser


def _configure_console() -> None:
    """Keep a TTY's encoding, but emit UTF-8 through pipes (DSH, tests, files)."""
    for stream in (sys.stdout, sys.stderr):
        if stream is None or not hasattr(stream, "reconfigure"):
            continue
        try:
            if getattr(stream, "isatty", lambda: False)():
                stream.reconfigure(errors="replace")
            else:
                stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


def main(argv: list[str] | None = None) -> int:
    _configure_console()
    parser = build_parser()
    namespace = parser.parse_args(argv)
    values = vars(namespace)
    spec = values.pop("_spec")
    values.pop("command", None)
    args = {key: value for key, value in values.items() if value is not None}
    result = registry.dispatch(spec.name, args)

    if os.getenv("TOOLCLI_JSON", "").strip().lower() in {"1", "true", "yes"}:
        # 机器可读通道固定 UTF-8，不受 Windows 控制台代码页影响。
        payload = json.dumps(result.to_dict(), ensure_ascii=False) + "\n"
        sys.stdout.buffer.write(payload.encode("utf-8"))
        sys.stdout.buffer.flush()
        return 0
    print(result.content)
    return 0 if result.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
