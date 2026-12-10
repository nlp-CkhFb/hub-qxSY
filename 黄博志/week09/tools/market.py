"""A-share quote lookup with a Sina primary and Tencent fallback."""

from __future__ import annotations

import re
from datetime import datetime
from typing import Any

from common.types import ToolResult
from . import http_utils, messages
from .base import ToolSpec, make_object_schema

_SINA_URL = "https://hq.sinajs.cn/list={symbol}"
_SINA_HEADERS = {
    "Referer": "https://finance.sina.com.cn",
    "Accept": "*/*",
}
_TENCENT_URL = "https://qt.gtimg.cn/q={symbol}"

_NAME_TO_SYMBOL = {
    "贵州茅台": "sh600519",
    "茅台": "sh600519",
    "平安银行": "sz000001",
    "招商银行": "sh600036",
    "中国平安": "sh601318",
    "宁德时代": "sz300750",
    "比亚迪": "sz002594",
    "五粮液": "sz000858",
    "工商银行": "sh601398",
    "隆基绿能": "sh601012",
    "东方财富": "sz300059",
}


class SymbolError(ValueError):
    pass


def normalize_symbol(symbol: str) -> str:
    """Normalize 600519 / sh600519 / 600519.SH / 贵州茅台 to sh600519."""
    if not isinstance(symbol, str) or not symbol.strip():
        raise SymbolError("股票代码不能为空")
    raw = symbol.strip().lower().replace(" ", "")
    if raw in _NAME_TO_SYMBOL:
        raw = _NAME_TO_SYMBOL[raw]

    if "." in raw:
        left, right = raw.split(".", 1)
        if left.isdigit() and right in ("sh", "sz", "bj"):
            raw = right + left
        elif left in ("sh", "sz", "bj") and right.isdigit():
            raw = left + right
        else:
            raise SymbolError(f"无法识别股票代码 {symbol!r}")

    if re.fullmatch(r"(sh|sz|bj)\d{6}", raw):
        return raw

    digits = re.sub(r"\D", "", raw)
    if len(digits) != 6:
        raise SymbolError(f"股票代码应为 6 位数字，实际为 {symbol!r}")

    if digits[0] in "69":
        prefix = "sh"
    elif digits[0] in "03":
        prefix = "sz"
    elif digits[0] in "48":
        prefix = "bj"
    else:
        prefix = "sh"
    return prefix + digits


def _to_float(value: str) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _money(value: float) -> str:
    return f"{value:.2f}"


def _pct(value: float) -> str:
    return f"{value:+.2f}%"


def _change(value: float) -> str:
    return f"{value:+.2f}"


def _parse_sina(text: str, symbol: str) -> ToolResult:
    match = re.search(r'="(.*)"', text)
    if not match:
        return ToolResult.failure(
            messages.empty_block("股票行情", "新浪接口没有返回可解析的数据", reasons=["代码可能不存在", "接口字段变化"], next_steps=["换用 6 位代码重试", "稍后再试"]),
            "empty",
        )
    fields = match.group(1).split(",")
    if len(fields) < 32 or not fields[3]:
        return ToolResult.failure(
            messages.empty_block("股票行情", f"没有找到 {symbol} 的行情", reasons=["代码不存在或已退市"], next_steps=["核对 6 位股票代码", "换一只股票"]),
            "empty",
        )

    name = fields[0] or symbol
    open_price = _to_float(fields[1])
    prev_close = _to_float(fields[2])
    current = _to_float(fields[3])
    high = _to_float(fields[4])
    low = _to_float(fields[5])
    volume = _to_float(fields[8])
    amount = _to_float(fields[9])
    trade_date = fields[30] if len(fields) > 30 else ""
    trade_time = fields[31] if len(fields) > 31 else ""

    change = current - prev_close
    pct = (change / prev_close * 100.0) if prev_close else 0.0
    as_of = f"{trade_date} {trade_time}".strip() or datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    content = messages.ok_block(
        "股票行情",
        f"{name}（{symbol}）{_money(current)} 元",
        items=[
            f"涨跌：{_change(change)}（{_pct(pct)}）",
            f"今开：{_money(open_price)}；昨收：{_money(prev_close)}",
            f"最高：{_money(high)}；最低：{_money(low)}",
            f"成交量：{volume / 100:.0f} 手；成交额：{amount / 1e8:.2f} 亿元",
        ],
        source="新浪财经",
        as_of=as_of,
    )
    return ToolResult.success(
        content,
        data={
            "symbol": symbol,
            "name": name,
            "price": current,
            "open": open_price,
            "prev_close": prev_close,
            "high": high,
            "low": low,
            "volume": volume,
            "amount": amount,
            "change": change,
            "pct": pct,
            "as_of": as_of,
        },
    )


def _parse_tencent(text: str, symbol: str) -> ToolResult:
    match = re.search(r'="(.*)"', text)
    if not match:
        return ToolResult.failure(
            messages.empty_block("股票行情", "腾讯接口没有返回可解析的数据", reasons=["代码可能不存在"], next_steps=["换用 6 位代码重试"]),
            "empty",
        )
    fields = match.group(1).split("~")
    if len(fields) < 38 or not fields[3]:
        return ToolResult.failure(
            messages.empty_block("股票行情", f"没有找到 {symbol} 的行情", reasons=["代码不存在或已退市"], next_steps=["核对 6 位股票代码"]),
            "empty",
        )

    name = fields[1] or symbol
    current = _to_float(fields[3])
    prev_close = _to_float(fields[4])
    open_price = _to_float(fields[5])
    high = _to_float(fields[33])
    low = _to_float(fields[34])
    volume = _to_float(fields[36])
    amount = _to_float(fields[37]) * 1e4  # Tencent reports 万元
    timestamp = fields[30] if len(fields) > 30 else ""
    if re.fullmatch(r"\d{14}", timestamp):
        as_of = datetime.strptime(timestamp, "%Y%m%d%H%M%S").strftime("%Y-%m-%d %H:%M:%S")
    else:
        as_of = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    change = current - prev_close
    pct = (change / prev_close * 100.0) if prev_close else 0.0
    content = messages.ok_block(
        "股票行情",
        f"{name}（{symbol}）{_money(current)} 元",
        items=[
            f"涨跌：{_change(change)}（{_pct(pct)}）",
            f"今开：{_money(open_price)}；昨收：{_money(prev_close)}",
            f"最高：{_money(high)}；最低：{_money(low)}",
            f"成交量：{volume:.0f} 手；成交额：{amount / 1e8:.2f} 亿元",
        ],
        source="腾讯财经",
        as_of=as_of,
    )
    return ToolResult.success(
        content,
        data={
            "symbol": symbol,
            "name": name,
            "price": current,
            "open": open_price,
            "prev_close": prev_close,
            "high": high,
            "low": low,
            "volume": volume,
            "amount": amount,
            "change": change,
            "pct": pct,
            "as_of": as_of,
        },
    )


def get_stock_quote(symbol: str) -> ToolResult:
    """Fetch a real-time A-share quote."""
    try:
        normalized = normalize_symbol(symbol)
    except SymbolError as exc:
        return ToolResult.failure(
            messages.param_block("get_stock_quote", "symbol", "6 位 A 股代码，如 600519 / sh600519 / 贵州茅台", symbol, "600519"),
            "invalid_args",
        )

    sina = http_utils.request(
        _SINA_URL.format(symbol=normalized),
        headers=_SINA_HEADERS,
        encoding="gbk",
        timeout=8.0,
    )
    first_failure: ToolResult | None = None
    if sina.ok:
        parsed = _parse_sina(str(sina.data), normalized)
        if parsed.ok:
            return parsed
        first_failure = parsed
    else:
        first_failure = ToolResult.failure(
            messages.fail_block(
                "股票行情",
                f"新浪接口失败：{sina.error}",
                next_steps=["重试", "换腾讯接口"],
            ),
            sina.error_type or "exec_error",
        )

    tencent = http_utils.request(_TENCENT_URL.format(symbol=normalized), encoding="gbk", timeout=8.0)
    if tencent.ok:
        parsed = _parse_tencent(str(tencent.data), normalized)
        if parsed.ok:
            parsed.meta["fallback"] = "tencent"
            return parsed
        if first_failure is None:
            first_failure = parsed

    if first_failure is not None:
        return first_failure
    return ToolResult.failure(
        messages.fail_block("股票行情", "新浪和腾讯接口都没有返回数据", next_steps=["稍后重试", "检查网络"]),
        "exec_error",
    )


SPEC = ToolSpec(
    name="get_stock_quote",
    description="查询 A 股实时行情（价格、涨跌幅、今开、昨收、最高、最低、成交量、成交额）。支持 600519、sh600519、600519.SH 或股票名称。",
    parameters=make_object_schema(
        {"symbol": {"type": "string", "description": "股票代码或名称，例如 600519、sh600519、贵州茅台"}},
        ["symbol"],
    ),
    handler=get_stock_quote,
    cli_name="quote",
    cli_help="A 股实时行情",
    network=True,
    tags=("finance", "network"),
)
