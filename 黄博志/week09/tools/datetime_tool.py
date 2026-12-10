"""Small, explicit date arithmetic tool.  The model should not do date math in
its head: month lengths, leap years, and weekday offsets are exactly where
language models drift.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta

from common.types import ToolResult
from . import messages
from .base import ToolSpec, make_object_schema

_WEEKDAYS = ("星期一", "星期二", "星期三", "星期四", "星期五", "星期六", "星期日")


def _parse_date(value: str, field: str) -> date:
    text = value.strip()
    for fmt in ("%Y-%m-%d", "%Y/%m/%d", "%Y%m%d"):
        try:
            return datetime.strptime(text, fmt).date()
        except ValueError:
            continue
    raise ValueError(f"{field} 必须是 YYYY-MM-DD 格式，实际为 {value!r}")


def _weekday_cn(value: date) -> str:
    return _WEEKDAYS[value.weekday()]


def datetime_calc(
    operation: str,
    date: str | None = None,
    end: str | None = None,
    days: int | None = None,
) -> ToolResult:
    """Do one explicit date operation."""
    today = datetime.now().date()

    if operation == "now":
        now = datetime.now()
        content = messages.ok_block(
            "日期时间",
            f"当前时间：{now.strftime('%Y-%m-%d %H:%M:%S')}（{_weekday_cn(now.date())}）",
            items=[
                f"日期：{now.date().isoformat()}",
                f"ISO 周：{now.isocalendar().year}-W{now.isocalendar().week:02d}",
                "时区：本机本地时区",
            ],
            as_of=now.strftime("%Y-%m-%d %H:%M:%S"),
        )
        return ToolResult.success(
            content,
            data={
                "datetime": now.isoformat(timespec="seconds"),
                "date": now.date().isoformat(),
                "weekday": _weekday_cn(now.date()),
            },
        )

    if operation == "add_days":
        if days is None:
            return ToolResult.failure(
                messages.param_block("datetime_calc", "days", "整数天数，可为负", days, "7"),
                "invalid_args",
            )
        if isinstance(days, bool) or not isinstance(days, int):
            return ToolResult.failure(
                messages.param_block("datetime_calc", "days", "整数天数，可为负", days, "7"),
                "invalid_args",
            )
        if not -365000 <= days <= 365000:
            return ToolResult.failure(
                messages.param_block("datetime_calc", "days", "-365000 到 365000 之间", days, "7"),
                "invalid_args",
            )
        try:
            base = _parse_date(date, "date") if date else today
        except ValueError as exc:
            return ToolResult.failure(
                messages.param_block("datetime_calc", "date", "有效日期，格式 YYYY-MM-DD", date, "2026-12-10"),
                "invalid_args",
            )
        target = base + timedelta(days=days)
        content = messages.ok_block(
            "日期计算",
            f"{base.isoformat()} {days:+d} 天 = {target.isoformat()}（{_weekday_cn(target)}）",
            items=[f"起始：{base.isoformat()}（{_weekday_cn(base)}）", f"结果：{target.isoformat()}"],
            note="按公历自然日计算，跨月/闰年由日期库处理。",
        )
        return ToolResult.success(
            content,
            data={
                "operation": operation,
                "start": base.isoformat(),
                "days": days,
                "result": target.isoformat(),
                "weekday": _weekday_cn(target),
            },
        )

    if operation == "diff_days":
        if not date or not end:
            missing = "date" if not date else "end"
            return ToolResult.failure(
                messages.param_block("datetime_calc", missing, "YYYY-MM-DD", None, "2026-12-01"),
                "invalid_args",
            )
        try:
            start = _parse_date(date, "date")
            finish = _parse_date(end, "end")
        except ValueError as exc:
            return ToolResult.failure(
                messages.param_block("datetime_calc", "date/end", "有效日期，格式 YYYY-MM-DD", f"{date} / {end}", "2026-12-01 / 2026-12-10"),
                "invalid_args",
            )
        delta = (finish - start).days
        content = messages.ok_block(
            "日期差",
            f"{start.isoformat()} 到 {finish.isoformat()} 相差 {delta} 天",
            items=[f"起点：{start.isoformat()}（{_weekday_cn(start)}）", f"终点：{finish.isoformat()}（{_weekday_cn(finish)}）"],
            note="结果 = 终点 - 起点；负数表示终点早于起点。",
        )
        return ToolResult.success(
            content,
            data={
                "operation": operation,
                "start": start.isoformat(),
                "end": finish.isoformat(),
                "days": delta,
            },
        )

    if operation == "weekday":
        try:
            target = _parse_date(date, "date") if date else today
        except ValueError:
            return ToolResult.failure(
                messages.param_block("datetime_calc", "date", "有效日期，格式 YYYY-MM-DD", date, "2026-12-10"),
                "invalid_args",
            )
        content = messages.ok_block(
            "星期查询",
            f"{target.isoformat()} 是 {_weekday_cn(target)}",
            as_of=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        )
        return ToolResult.success(
            content,
            data={"operation": operation, "date": target.isoformat(), "weekday": _weekday_cn(target)},
        )

    return ToolResult.failure(
        messages.param_block(
            "datetime_calc",
            "operation",
            "now、add_days、diff_days、weekday 之一",
            operation,
            "add_days",
        ),
        "invalid_args",
    )


SPEC = ToolSpec(
    name="datetime_calc",
    description=(
        "日期时间计算。operation=now 查询当前时间；add_days 在 date 上加 days 天；"
        "diff_days 计算 end - date 的天数；weekday 查询某天是星期几。日期格式 YYYY-MM-DD。"
    ),
    parameters=make_object_schema(
        {
            "operation": {
                "type": "string",
                "enum": ["now", "add_days", "diff_days", "weekday"],
                "description": "要执行的操作",
            },
            "date": {"type": "string", "description": "起始日期 YYYY-MM-DD，默认今天"},
            "end": {"type": "string", "description": "diff_days 的结束日期 YYYY-MM-DD"},
            "days": {"type": "integer", "description": "add_days 的天数，可为负"},
        },
        ["operation"],
    ),
    handler=datetime_calc,
    cli_name="date",
    cli_help="日期时间计算",
    tags=("time", "local"),
)
