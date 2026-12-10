"""Unit conversion with explicit dimensions and absolute-zero checks."""

from __future__ import annotations

import math
from typing import Any

from common.types import ToolResult
from . import messages
from .base import ToolSpec, make_object_schema

# canonical unit -> factor to the dimension's base unit
_LINEAR: dict[str, dict[str, float]] = {
    "length": {
        "m": 1.0,
        "km": 1000.0,
        "cm": 0.01,
        "mm": 0.001,
        "mile": 1609.344,
        "yard": 0.9144,
        "foot": 0.3048,
        "inch": 0.0254,
        "nmi": 1852.0,
    },
    "mass": {
        "kg": 1.0,
        "g": 0.001,
        "mg": 1e-6,
        "t": 1000.0,
        "lb": 0.45359237,
        "oz": 0.028349523125,
    },
    "data": {
        "b": 1.0,
        "kb": 1000.0,
        "mb": 1e6,
        "gb": 1e9,
        "tb": 1e12,
        "kib": 1024.0,
        "mib": 1048576.0,
        "gib": 1073741824.0,
    },
    "time": {
        "s": 1.0,
        "min": 60.0,
        "h": 3600.0,
        "day": 86400.0,
        "week": 604800.0,
    },
    "speed": {
        "m/s": 1.0,
        "km/h": 1000.0 / 3600.0,
        "mph": 0.44704,
        "knot": 0.5144444444,
    },
    "area": {
        "m2": 1.0,
        "km2": 1e6,
        "cm2": 1e-4,
        "ha": 10000.0,
        "acre": 4046.8564224,
    },
    "volume": {
        "l": 1.0,
        "ml": 0.001,
        "m3": 1000.0,
        "gal": 3.785411784,
        "qt": 0.946352946,
    },
}

_ALIASES: dict[str, tuple[str, float]] = {}
for _dim, _units in _LINEAR.items():
    for _canonical, _factor in _units.items():
        _ALIASES[_canonical] = (_dim, _factor)

_ALIASES.update(
    {
        "米": ("length", 1.0),
        "千米": ("length", 1000.0),
        "公里": ("length", 1000.0),
        "厘米": ("length", 0.01),
        "毫米": ("length", 0.001),
        "英里": ("length", 1609.344),
        "码": ("length", 0.9144),
        "英尺": ("length", 0.3048),
        "英寸": ("length", 0.0254),
        "海里": ("length", 1852.0),
        "千克": ("mass", 1.0),
        "公斤": ("mass", 1.0),
        "克": ("mass", 0.001),
        "毫克": ("mass", 1e-6),
        "吨": ("mass", 1000.0),
        "磅": ("mass", 0.45359237),
        "盎司": ("mass", 0.028349523125),
        "字节": ("data", 1.0),
        "千字节": ("data", 1000.0),
        "兆字节": ("data", 1e6),
        "吉字节": ("data", 1e9),
        "太字节": ("data", 1e12),
        "秒": ("time", 1.0),
        "分钟": ("time", 60.0),
        "小时": ("time", 3600.0),
        "天": ("time", 86400.0),
        "周": ("time", 604800.0),
        "米每秒": ("speed", 1.0),
        "公里每小时": ("speed", 1000.0 / 3600.0),
        "英里每小时": ("speed", 0.44704),
        "节": ("speed", 0.5144444444),
        "平方米": ("area", 1.0),
        "平方公里": ("area", 1e6),
        "公顷": ("area", 10000.0),
        "英亩": ("area", 4046.8564224),
        "升": ("volume", 1.0),
        "毫升": ("volume", 0.001),
        "立方米": ("volume", 1000.0),
        "加仑": ("volume", 3.785411784),
    }
)

_TEMPERATURE_ALIASES = {
    "c": "c",
    "°c": "c",
    "摄氏度": "c",
    "celsius": "c",
    "f": "f",
    "°f": "f",
    "华氏度": "f",
    "fahrenheit": "f",
    "k": "k",
    "开尔文": "k",
    "kelvin": "k",
}


def _lookup(unit: str) -> tuple[str, float] | tuple[str, str] | None:
    key = unit.strip().lower()
    if key in _TEMPERATURE_ALIASES:
        return ("temperature", _TEMPERATURE_ALIASES[key])
    return _ALIASES.get(key)


def _to_celsius(value: float, unit: str) -> float:
    if unit == "c":
        return value
    if unit == "f":
        return (value - 32.0) * 5.0 / 9.0
    return value - 273.15


def _from_celsius(value: float, unit: str) -> float:
    if unit == "c":
        return value
    if unit == "f":
        return value * 9.0 / 5.0 + 32.0
    return value + 273.15


def _fmt(value: float) -> str:
    if abs(value) < 1e-12:
        return "0"
    if abs(value) >= 1e9 or abs(value) < 1e-6:
        return f"{value:.6g}"
    return f"{value:.6f}".rstrip("0").rstrip(".")


def convert_units(value: float, from_unit: str, to_unit: str) -> ToolResult:
    """Convert ``value`` from one unit to another."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        return ToolResult.failure(
            messages.param_block("convert_units", "value", "有限实数", value, "100"),
            "invalid_args",
        )
    if not isinstance(from_unit, str) or not isinstance(to_unit, str):
        return ToolResult.failure(
            messages.param_block(
                "convert_units", "from_unit/to_unit", "单位字符串", f"{from_unit!r} / {to_unit!r}", "km / mile"
            ),
            "invalid_args",
        )

    src = _lookup(from_unit)
    dst = _lookup(to_unit)
    if src is None:
        return ToolResult.failure(
            messages.param_block(
                "convert_units",
                "from_unit",
                "已知单位，例如 km、mile、kg、GB、c、f、k",
                from_unit,
                "km",
            ),
            "invalid_args",
        )
    if dst is None:
        return ToolResult.failure(
            messages.param_block(
                "convert_units",
                "to_unit",
                "已知单位，例如 km、mile、kg、GB、c、f、k",
                to_unit,
                "mile",
            ),
            "invalid_args",
        )

    src_dim, src_factor = src
    dst_dim, dst_factor = dst
    if src_dim != dst_dim:
        return ToolResult.failure(
            messages.param_block(
                "convert_units",
                "from_unit -> to_unit",
                f"同一维度（{src_dim} 不能换算成 {dst_dim}）",
                f"{from_unit} -> {to_unit}",
                "km -> mile",
            ),
            "invalid_args",
        )

    if src_dim == "temperature":
        celsius = _to_celsius(float(value), str(src_factor))
        if celsius < -273.15 - 1e-9:
            return ToolResult.failure(
                messages.param_block(
                    "convert_units", "value", "不低于绝对零度（-273.15 °C）", value, "0"
                ),
                "invalid_args",
            )
        result = _from_celsius(celsius, str(dst_factor))
        factor_note = "温度按摄氏度中转，并校验绝对零度"
    else:
        base = float(value) * float(src_factor)
        result = base / float(dst_factor)
        factor_note = f"1 {from_unit} = {_fmt(float(src_factor) / float(dst_factor))} {to_unit}"

    content = messages.ok_block(
        "单位换算",
        f"{_fmt(float(value))} {from_unit} = {_fmt(result)} {to_unit}",
        items=[
            f"类别：{src_dim}",
            f"换算：{factor_note}",
        ],
        note="使用国际单位制换算系数；结果为近似值。",
    )
    return ToolResult.success(
        content,
        data={
            "value": float(value),
            "from_unit": from_unit,
            "to_unit": to_unit,
            "result": result,
            "dimension": src_dim,
        },
    )


SPEC = ToolSpec(
    name="convert_units",
    description=(
        "进行单位换算。支持长度、重量、数据量、时间、速度、面积、体积和温度。"
        "输入必须是同一维度；例如 km->mile、kg->lb、GB->MB、摄氏度->华氏度。"
    ),
    parameters=make_object_schema(
        {
            "value": {"type": "number", "description": "要换算的数值"},
            "from_unit": {"type": "string", "description": "原单位，例如 km、kg、GB、摄氏度"},
            "to_unit": {"type": "string", "description": "目标单位，例如 mile、lb、MB、华氏度"},
        },
        ["value", "from_unit", "to_unit"],
    ),
    handler=convert_units,
    cli_name="convert",
    cli_help="单位换算",
    tags=("math", "local"),
)
