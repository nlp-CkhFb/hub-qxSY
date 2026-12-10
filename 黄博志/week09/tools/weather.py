"""Open-Meteo weather: geocode a city, then fetch a short forecast."""

from __future__ import annotations

from datetime import datetime

from common.types import ToolResult
from . import http_utils, messages
from .base import ToolSpec, make_object_schema

_GEO_URL = "https://geocoding-api.open-meteo.com/v1/search"
_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"

_WMO = {
    0: "晴",
    1: "大致晴朗",
    2: "局部多云",
    3: "阴",
    45: "雾",
    48: "雾凇",
    51: "小毛毛雨",
    53: "毛毛雨",
    55: "大毛毛雨",
    56: "冻毛毛雨",
    57: "强冻毛毛雨",
    61: "小雨",
    63: "中雨",
    65: "大雨",
    66: "冻雨",
    67: "强冻雨",
    71: "小雪",
    73: "中雪",
    75: "大雪",
    77: "米雪",
    80: "阵雨",
    81: "中阵雨",
    82: "强阵雨",
    85: "阵雪",
    86: "强阵雪",
    95: "雷阵雨",
    96: "雷阵雨伴小冰雹",
    99: "雷阵雨伴大冰雹",
}


def _describe(code: int) -> str:
    return _WMO.get(int(code), f"天气代码 {code}")


def get_weather(city: str, days: int = 3) -> ToolResult:
    """Return a daily forecast for a city name."""
    if not isinstance(city, str) or not city.strip():
        return ToolResult.failure(
            messages.param_block("get_weather", "city", "城市名，例如 北京、上海", city, "北京"),
            "invalid_args",
        )
    city = city.strip()
    if isinstance(days, bool) or not isinstance(days, int) or not 1 <= days <= 7:
        return ToolResult.failure(
            messages.param_block("get_weather", "days", "1 到 7 之间的整数", days, "3"),
            "invalid_args",
        )

    geo = http_utils.request(
        _GEO_URL,
        params={"name": city, "count": 1, "language": "zh", "format": "json"},
        as_json=True,
        timeout=10.0,
    )
    if not geo.ok:
        return ToolResult.failure(
            messages.fail_block("天气查询", f"地理编码失败：{geo.error}", next_steps=["稍后重试", "换一个城市名"]),
            geo.error_type or "exec_error",
        )
    results = (geo.data or {}).get("results") or []
    if not results:
        return ToolResult.failure(
            messages.empty_block(
                "天气查询",
                f"没有找到城市“{city}”",
                reasons=["城市名可能不完整或不在 Open-Meteo 覆盖范围内"],
                next_steps=["换用更常见的城市名", "尝试拼音，例如 Beijing"],
            ),
            "empty",
        )

    place = results[0]
    name = place.get("name", city)
    admin = place.get("admin1", "")
    country = place.get("country", "")
    location = "，".join(part for part in (name, admin, country) if part)
    latitude = place.get("latitude")
    longitude = place.get("longitude")

    forecast = http_utils.request(
        _FORECAST_URL,
        params={
            "latitude": latitude,
            "longitude": longitude,
            "daily": "weather_code,temperature_2m_max,temperature_2m_min,precipitation_probability_max,wind_speed_10m_max",
            "timezone": "auto",
            "forecast_days": days,
        },
        as_json=True,
        timeout=10.0,
    )
    if not forecast.ok:
        return ToolResult.failure(
            messages.fail_block("天气查询", f"预报接口失败：{forecast.error}", next_steps=["稍后重试", "换一个城市"]),
            forecast.error_type or "exec_error",
        )

    daily = (forecast.data or {}).get("daily") or {}
    dates = daily.get("time") or []
    codes = daily.get("weather_code") or []
    highs = daily.get("temperature_2m_max") or []
    lows = daily.get("temperature_2m_min") or []
    rains = daily.get("precipitation_probability_max") or []
    winds = daily.get("wind_speed_10m_max") or []
    if not dates:
        return ToolResult.failure(
            messages.empty_block("天气查询", f"没有拿到“{city}”的预报", reasons=["接口返回空"], next_steps=["稍后重试"]),
            "empty",
        )

    lines = []
    rows = []
    for index, date in enumerate(dates[:days]):
        code = int(codes[index]) if index < len(codes) else -1
        high = highs[index] if index < len(highs) else None
        low = lows[index] if index < len(lows) else None
        rain = rains[index] if index < len(rains) else None
        wind = winds[index] if index < len(winds) else None
        desc = _describe(code)
        pieces = [f"{date}：{desc}"]
        if high is not None and low is not None:
            pieces.append(f"{low:.1f}~{high:.1f}°C")
        if rain is not None:
            pieces.append(f"降水概率 {rain}%")
        if wind is not None:
            pieces.append(f"最大风速 {wind:.1f} km/h")
        lines.append("，".join(pieces))
        rows.append(
            {
                "date": date,
                "weather": desc,
                "temp_min": low,
                "temp_max": high,
                "precipitation_probability_max": rain,
                "wind_speed_10m_max": wind,
            }
        )

    content = messages.ok_block(
        "天气查询",
        f"{location} 未来 {len(rows)} 天天气",
        lines=lines,
        source="Open-Meteo",
        as_of=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        note="预报会变化，出行前请再看一次；温度为当地时区。",
    )
    return ToolResult.success(
        content,
        data={"city": city, "location": location, "latitude": latitude, "longitude": longitude, "days": rows},
    )


SPEC = ToolSpec(
    name="get_weather",
    description="查询城市未来 1-7 天的天气：天气现象、最低/最高温、降水概率、最大风速。",
    parameters=make_object_schema(
        {
            "city": {"type": "string", "description": "城市名，例如 北京、上海、深圳"},
            "days": {
                "type": "integer",
                "description": "预报天数，1-7，默认 3",
                "default": 3,
                "minimum": 1,
                "maximum": 7,
            },
        },
        ["city"],
    ),
    handler=get_weather,
    cli_name="weather",
    cli_help="城市天气预报",
    network=True,
    tags=("weather", "network"),
)
