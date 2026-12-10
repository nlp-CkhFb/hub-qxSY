"""Single source of truth for tool schemas + dispatch.

Every transport (function call, CLI, MCP) reads the same ``ToolSpec`` objects.
That is what keeps the three modes comparable instead of three drifting demos.
"""

from __future__ import annotations

import json
import re
import time
from typing import Any

from common.types import ToolResult
from . import messages, mock_store
from .base import ToolSpec
from .calc import SPEC as CALC_SPEC
from .datetime_tool import SPEC as DATETIME_SPEC
from .market import SPEC as STOCK_SPEC, SymbolError, normalize_symbol
from .news import SPEC as NEWS_SPEC
from .text import REGEX_EXTRACT_SPEC, TEXT_STATS_SPEC
from .units import SPEC as UNITS_SPEC
from .weather import SPEC as WEATHER_SPEC

ALL_SPECS: tuple[ToolSpec, ...] = (
    CALC_SPEC,
    UNITS_SPEC,
    DATETIME_SPEC,
    TEXT_STATS_SPEC,
    REGEX_EXTRACT_SPEC,
    STOCK_SPEC,
    NEWS_SPEC,
    WEATHER_SPEC,
)

_BY_NAME: dict[str, ToolSpec] = {spec.name: spec for spec in ALL_SPECS}

_EXAMPLES: dict[str, dict[str, Any]] = {
    "calculate": {"expression": "(12+8)*3", "precision": 10},
    "convert_units": {"value": 100, "from_unit": "km", "to_unit": "mile"},
    "datetime_calc": {"operation": "add_days", "date": "2026-12-10", "days": 7},
    "text_stats": {"text": "Hello 世界"},
    "regex_extract": {"text": "订单 A123", "pattern": r"\d+"},
    "get_stock_quote": {"symbol": "600519"},
    "search_news": {"keyword": "茅台"},
    "get_weather": {"city": "北京", "days": 3},
}


def all_specs(names: list[str] | None = None) -> list[ToolSpec]:
    if names is None:
        return list(ALL_SPECS)
    missing = [name for name in names if name not in _BY_NAME]
    if missing:
        raise KeyError(f"未知工具：{', '.join(missing)}")
    return [_BY_NAME[name] for name in names]


def get_spec(name: str) -> ToolSpec | None:
    return _BY_NAME.get(name)


def get_specs(names: list[str] | None = None) -> list[dict[str, Any]]:
    """OpenAI ``tools`` array."""
    return [spec.openai_schema() for spec in all_specs(names)]


def _example_for(tool: str) -> str:
    return json.dumps(_EXAMPLES.get(tool, {}), ensure_ascii=False)


def _type_error(tool: str, field: str, expected: str, got: Any) -> ToolResult:
    return ToolResult.failure(
        messages.param_block(tool, field, expected, got, _example_for(tool)),
        "invalid_args",
    )


def _coerce(schema: dict[str, Any], value: Any) -> tuple[bool, Any]:
    kind = schema.get("type")
    if kind == "integer":
        if isinstance(value, bool):
            return False, value
        if isinstance(value, int):
            return True, value
        if isinstance(value, str) and re.fullmatch(r"[+-]?\d+", value.strip()):
            return True, int(value)
        return False, value
    if kind == "number":
        if isinstance(value, bool):
            return False, value
        if isinstance(value, (int, float)):
            return True, float(value)
        if isinstance(value, str):
            try:
                return True, float(value)
            except ValueError:
                return False, value
        return False, value
    if kind == "string":
        return isinstance(value, str), value
    if kind == "boolean":
        return isinstance(value, bool), value
    if kind == "array":
        return isinstance(value, list), value
    if kind == "object":
        return isinstance(value, dict), value
    return True, value


def validate_args(spec: ToolSpec, args: dict[str, Any]) -> tuple[dict[str, Any] | None, ToolResult | None]:
    """Validate and lightly coerce model-supplied JSON arguments."""
    if not isinstance(args, dict):
        return None, _type_error(spec.name, "args", "JSON 对象", type(args).__name__)

    properties = spec.properties
    required = spec.required
    cleaned: dict[str, Any] = {}

    for key in args:
        if key not in properties:
            return None, _type_error(spec.name, key, "该工具没有这个参数", key)

    for key in required:
        if key not in args:
            return None, _type_error(spec.name, key, "必填参数", "<缺失>")

    for key, schema in properties.items():
        if key not in args:
            continue
        value = args[key]
        ok, converted = _coerce(schema, value)
        if not ok:
            return None, _type_error(spec.name, key, f"{schema.get('type')} 类型", value)
        if "enum" in schema and converted not in schema["enum"]:
            return None, _type_error(spec.name, key, f"取值 {schema['enum']}", converted)
        if "minimum" in schema and isinstance(converted, (int, float)) and converted < schema["minimum"]:
            return None, _type_error(spec.name, key, f">= {schema['minimum']}", converted)
        if "maximum" in schema and isinstance(converted, (int, float)) and converted > schema["maximum"]:
            return None, _type_error(spec.name, key, f"<= {schema['maximum']}", converted)
        cleaned[key] = converted

    return cleaned, None


def dispatch(name: str, args: dict[str, Any] | None = None, *, use_mock: bool | None = None) -> ToolResult:
    """Validate, optionally replay a fixture, then call the handler.

    Never raises for bad model output: every failure becomes a ``ToolResult``
    with an error type the harness can put back into the conversation.
    """
    started = time.perf_counter()
    spec = _BY_NAME.get(name)
    if spec is None:
        result = ToolResult.failure(
            messages.fail_block(
                "工具调用",
                f"未知工具 {name!r}",
                next_steps=[f"可用工具：{', '.join(_BY_NAME)}"],
            ),
            "invalid_args",
        )
        result.meta["tool"] = name
        return result

    cleaned, error = validate_args(spec, args or {})
    if error is not None:
        error.meta["tool"] = name
        error.latency_ms = int((time.perf_counter() - started) * 1000)
        return error

    assert cleaned is not None

    if name == "get_stock_quote":
        try:
            cleaned["symbol"] = normalize_symbol(cleaned["symbol"])
        except SymbolError as exc:
            error = ToolResult.failure(
                messages.param_block(
                    "get_stock_quote",
                    "symbol",
                    "6 位 A 股代码，如 600519 / sh600519 / 贵州茅台",
                    cleaned.get("symbol"),
                    "600519",
                ),
                "invalid_args",
            )
            error.meta["tool"] = name
            return error

    mock_enabled = mock_store.enabled() if use_mock is None else use_mock
    if mock_enabled and spec.network:
        forced = mock_store.forced_error(name, cleaned)
        if forced is not None:
            forced.latency_ms = int((time.perf_counter() - started) * 1000)
            forced.meta.setdefault("tool", name)
            return forced
        hit = mock_store.lookup(name, cleaned)
        if hit is not None:
            hit.latency_ms = hit.latency_ms or int((time.perf_counter() - started) * 1000)
            hit.meta.setdefault("tool", name)
            return hit
        return ToolResult.failure(
            messages.empty_block(
                "工具调用",
                f"mock 模式没有命中 {name} 的录制数据",
                reasons=[f"参数：{json.dumps(cleaned, ensure_ascii=False)}"],
                next_steps=["在 tools/fixtures.json 中补一条 fixture", "或取消 TOOLS_MOCK 走真实请求"],
            ),
            "empty",
            meta={"tool": name, "mock": True},
        )

    try:
        result = spec.handler(**cleaned)
    except TypeError as exc:
        result = ToolResult.failure(
            messages.fail_block(
                "工具执行",
                f"参数不匹配：{exc}",
                next_steps=["检查参数名和类型", "参考工具 schema"],
            ),
            "invalid_args",
        )
    except Exception as exc:  # noqa: BLE001 - a tool must never crash the loop
        result = ToolResult.failure(
            messages.fail_block(
                "工具执行",
                f"{type(exc).__name__}: {exc}",
                next_steps=["检查输入", "稍后重试"],
            ),
            "exec_error",
        )

    if not isinstance(result, ToolResult):
        result = ToolResult.failure(
            messages.fail_block("工具执行", f"{name} 的 handler 没有返回 ToolResult"),
            "exec_error",
        )
    result.latency_ms = result.latency_ms or int((time.perf_counter() - started) * 1000)
    result.meta.setdefault("tool", name)
    return result


def dispatch_json(name: str, args_json: str | None) -> ToolResult:
    """CLI transport: parse one JSON object, then dispatch."""
    raw = (args_json or "").strip()
    if not raw:
        return dispatch(name, {})
    try:
        args = json.loads(raw)
    except ValueError as exc:
        return ToolResult.failure(
            messages.param_block(name, "args", "合法 JSON 对象", raw[:120], '{"expression": "2+2"}'),
            "invalid_args",
        )
    if not isinstance(args, dict):
        return ToolResult.failure(
            messages.param_block(name, "args", "JSON 对象", type(args).__name__, '{"expression": "2+2"}'),
            "invalid_args",
        )
    return dispatch(name, args)
