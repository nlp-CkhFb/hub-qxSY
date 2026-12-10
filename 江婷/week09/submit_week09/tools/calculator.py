"""
计算器工具集 —— 第九周作业自设计的工具

为什么选计算器：作业允许「也可以做计算器」，而且计算器是纯本地运算，
不需要任何 API Key、不受网络影响，评测的失败态（除数为 0、负数开方）
是确定的，比抓网页接口更可复现。

六个工具对应一个「两步组合」的完整空间：
  add / subtract / multiply / divide / power / sqrt

设计继续遵守老师那一条最重要的约定：**工具的返回值是给模型看的提示词**。
成功要给清结果，失败要给三要素（发生了什么 / 为什么 / 下一步怎么办），
不能只抛异常让模型在原地看着一个 traceback 猜。
"""

import math

from . import messages


def _fmt(value) -> str:
    """数字格式化：整数不带小数尾巴，小数去掉多余的 0；不用千分位逗号。"""
    if isinstance(value, int):
        return str(value)
    try:
        f = float(value)
    except (TypeError, ValueError):
        return str(value)
    if f.is_integer():
        return str(int(f))
    return f"{f:.10f}".rstrip("0").rstrip(".")


def _to_number(value, field: str, tool: str):
    """把参数转成 float；失败返回 (None, 错误结果)，交给调用方直接返回。"""
    try:
        return float(value), None
    except (TypeError, ValueError):
        err = {
            "ok": False,
            "error_type": "exec_error",
            "latency_ms": 0,
            "data": None,
            "content": messages.param_block(
                tool, field, "一个数字（整数或小数）", value,
                example=f'"{field}": 12 或 "{field}": 3.5',
            ),
        }
        return None, err


def _ok(tag: str, headline: str, value: float, note: str | None = None) -> dict:
    return {
        "ok": True,
        "error_type": None,
        "latency_ms": 0,
        "data": {"value": value},
        "content": messages.ok_block(
            tag, headline,
            items=[f"结果 = {_fmt(value)}"],
            note=note or "这是计算器工具算出的精确结果，回答时直接引用，不要自己改写数字。",
        ),
    }


def _fail(tag: str, reason: str, next_steps: list[str]) -> dict:
    return {
        "ok": False,
        "error_type": "exec_error",
        "latency_ms": 0,
        "data": None,
        "content": messages.fail_block(tag, reason, next_steps),
    }


def add(a, b) -> dict:
    x, err = _to_number(a, "a", "add")
    if err:
        return err
    y, err = _to_number(b, "b", "add")
    if err:
        return err
    return _ok("加法", f"{_fmt(x)} + {_fmt(y)}", x + y)


def subtract(a, b) -> dict:
    x, err = _to_number(a, "a", "subtract")
    if err:
        return err
    y, err = _to_number(b, "b", "subtract")
    if err:
        return err
    return _ok("减法", f"{_fmt(x)} - {_fmt(y)}", x - y)


def multiply(a, b) -> dict:
    x, err = _to_number(a, "a", "multiply")
    if err:
        return err
    y, err = _to_number(b, "b", "multiply")
    if err:
        return err
    return _ok("乘法", f"{_fmt(x)} × {_fmt(y)}", x * y)


def divide(a, b) -> dict:
    x, err = _to_number(a, "a", "divide")
    if err:
        return err
    y, err = _to_number(b, "b", "divide")
    if err:
        return err
    if y == 0:
        return _fail(
            "除法",
            "除数不能为 0：数学上除以 0 没有定义，这次计算无法完成。",
            [
                "把除数换成一个非 0 的数字重试",
                "如果题目本身就是要除以 0，如实告诉用户无法计算",
                "不要自己编一个结果，也不要用无穷大糊弄",
            ],
        )
    return _ok("除法", f"{_fmt(x)} ÷ {_fmt(y)}", x / y)


def power(base, exponent) -> dict:
    x, err = _to_number(base, "base", "power")
    if err:
        return err
    y, err = _to_number(exponent, "exponent", "power")
    if err:
        return err
    try:
        result = x ** y
    except (OverflowError, ValueError, ZeroDivisionError):
        return _fail(
            "乘方",
            f"{_fmt(x)} 的 {_fmt(y)} 次方算不出来（超出可计算范围或底数为 0 且指数为负）。",
            [
                "换一个更小的指数或别的底数重试",
                "仍算不出来就如实告知用户",
            ],
        )
    if isinstance(result, complex):
        return _fail(
            "乘方",
            f"{_fmt(x)} 的 {_fmt(y)} 次方在实数范围内没有结果。",
            [
                "换成非负底数或非整数指数以外的组合重试",
                "如实告诉用户在实数范围内无解",
            ],
        )
    return _ok("乘方", f"{_fmt(x)} 的 {_fmt(y)} 次方", result)


def sqrt(value) -> dict:
    x, err = _to_number(value, "value", "sqrt")
    if err:
        return err
    if x < 0:
        return _fail(
            "开方",
            f"{_fmt(x)} 是负数，在实数范围内不能开平方。",
            [
                "换成非负数重试",
                "如果题目确实要给负数开方，如实告诉用户实数范围内无解",
                "不要编一个虚数结果",
            ],
        )
    return _ok("开方", f"√{_fmt(x)}", math.sqrt(x))
