"""A calculator that never calls ``eval``.

The expression is parsed with :mod:`ast`, then every node is checked against a
small allow-list.  This is the difference between "a calculator tool" and "a
remote code execution tool with a calculator sticker".
"""

from __future__ import annotations

import ast
import math
import operator
from typing import Any

from common.types import ToolResult
from . import messages
from .base import ToolSpec, make_object_schema

MAX_EXPRESSION_CHARS = 256
MAX_NODES = 100
MAX_DEPTH = 30
MAX_EXPONENT = 1000
MAX_ABS_RESULT = 1e15

_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
    ast.FloorDiv: operator.floordiv,
}
_UNARYOPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}
_CONSTANTS = {
    "pi": math.pi,
    "e": math.e,
    "tau": math.tau,
}
_FUNCTIONS = {
    "sqrt": math.sqrt,
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "log": math.log,
    "exp": math.exp,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "floor": math.floor,
    "ceil": math.ceil,
    "factorial": math.factorial,
}
_MAX_ARGS = {
    "sqrt": 1,
    "abs": 1,
    "round": 2,
    "log": 2,
    "exp": 1,
    "sin": 1,
    "cos": 1,
    "tan": 1,
    "floor": 1,
    "ceil": 1,
    "factorial": 1,
}


class CalcError(ValueError):
    """A user-fixable expression problem."""


def _check_number(value: Any) -> int | float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise CalcError("只支持实数运算")
    if isinstance(value, float) and not math.isfinite(value):
        raise CalcError("数字必须是有限实数")
    return value


def _eval_node(node: ast.AST, depth: int) -> int | float:
    if depth > MAX_DEPTH:
        raise CalcError(f"表达式嵌套过深（上限 {MAX_DEPTH} 层）")

    if isinstance(node, ast.Expression):
        return _eval_node(node.body, depth + 1)

    if isinstance(node, ast.Constant):
        return _check_number(node.value)

    if isinstance(node, ast.Name):
        if node.id in _CONSTANTS:
            return _CONSTANTS[node.id]
        raise CalcError(f"未知名称 {node.id!r}；只支持 pi、e、tau")

    if isinstance(node, ast.UnaryOp):
        op = _UNARYOPS.get(type(node.op))
        if op is None:
            raise CalcError(f"不支持的一元运算 {type(node.op).__name__}")
        return op(_eval_node(node.operand, depth + 1))

    if isinstance(node, ast.BinOp):
        if isinstance(node.op, ast.BitXor):
            raise CalcError("不支持运算符 ^；乘方请用 **，例如 2**10")
        op = _BINOPS.get(type(node.op))
        if op is None:
            raise CalcError(f"不支持的运算符 {type(node.op).__name__}")
        left = _eval_node(node.left, depth + 1)
        right = _eval_node(node.right, depth + 1)
        if isinstance(node.op, ast.Pow):
            if abs(right) > MAX_EXPONENT and abs(left) > 1:
                raise CalcError(f"指数过大（上限 {MAX_EXPONENT}）")
        return op(left, right)

    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name):
            raise CalcError("只能调用白名单中的函数名")
        name = node.func.id
        if name not in _FUNCTIONS:
            raise CalcError(f"未知函数 {name!r}；可用：{', '.join(sorted(_FUNCTIONS))}")
        if node.keywords:
            raise CalcError("函数调用不支持关键字参数")
        max_args = _MAX_ARGS.get(name)
        if name in ("min", "max"):
            if not node.args:
                raise CalcError(f"{name} 至少需要 1 个参数")
        elif max_args is not None and len(node.args) > max_args:
            raise CalcError(f"{name} 最多接受 {max_args} 个参数")
        args = [_eval_node(arg, depth + 1) for arg in node.args]
        if name == "factorial":
            n = args[0]
            if not isinstance(n, int) or n < 0:
                raise CalcError("factorial 只接受非负整数")
            if n > 100:
                raise CalcError("factorial 参数过大（上限 100）")
        return _FUNCTIONS[name](*args)

    raise CalcError(f"不支持的语法节点 {type(node).__name__}")


def _format_number(value: int | float, precision: int) -> str:
    if isinstance(value, bool):
        raise CalcError("结果是布尔值，不是数字")
    if isinstance(value, int):
        return str(value)
    if not math.isfinite(value):
        raise CalcError("结果不是有限实数")
    if abs(value) < 1e-12:
        value = 0.0
    if value.is_integer() and abs(value) < MAX_ABS_RESULT:
        return str(int(value))
    return f"{value:.{precision}g}"


def _invalid(message: str, expression: str, example: str = "(12+8)*3") -> ToolResult:
    content = messages.param_block(
        "calculate",
        "expression",
        f"合法数学表达式；{message}",
        expression,
        example,
    )
    return ToolResult.failure(content, "invalid_args")


def calculate(expression: str, precision: int = 10) -> ToolResult:
    """Evaluate a safe arithmetic expression."""
    if not isinstance(expression, str) or not expression.strip():
        return _invalid("表达式不能为空", expression)
    expression = expression.strip()
    if len(expression) > MAX_EXPRESSION_CHARS:
        return _invalid(f"表达式过长（上限 {MAX_EXPRESSION_CHARS} 字符）", expression[:80] + "…")
    if not isinstance(precision, int) or isinstance(precision, bool) or not 1 <= precision <= 15:
        return ToolResult.failure(
            messages.param_block(
                "calculate",
                "precision",
                "1 到 15 之间的整数",
                precision,
                "10",
            ),
            "invalid_args",
        )

    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        return _invalid(f"语法错误：{exc.msg}", expression)
    except (ValueError, MemoryError):
        return _invalid("表达式无法解析", expression)

    nodes = list(ast.walk(tree))
    if len(nodes) > MAX_NODES:
        return _invalid(f"表达式过于复杂（节点上限 {MAX_NODES}）", expression[:80] + "…")

    try:
        value = _eval_node(tree, 0)
    except CalcError as exc:
        return _invalid(str(exc), expression)
    except ZeroDivisionError:
        return ToolResult.failure(
            messages.fail_block(
                "计算",
                "除数不能为 0",
                next_steps=["检查分母是否为零", "换一个非零分母重新计算"],
            ),
            "exec_error",
        )
    except (ValueError, OverflowError) as exc:
        return ToolResult.failure(
            messages.fail_block(
                "计算",
                f"无法完成计算：{exc}",
                next_steps=["检查函数定义域（例如 sqrt 的参数不能为负）", "缩小数值范围后重试"],
            ),
            "exec_error",
        )
    except TypeError as exc:
        return ToolResult.failure(
            messages.fail_block("计算", f"函数参数不匹配：{exc}", next_steps=["检查函数参数个数"]),
            "exec_error",
        )

    if isinstance(value, complex):
        return ToolResult.failure(
            messages.fail_block("计算", "结果不是实数", next_steps=["避免对负数开偶次方"]),
            "exec_error",
        )
    try:
        too_large = abs(value) > MAX_ABS_RESULT
    except OverflowError:
        too_large = True
    if too_large:
        return ToolResult.failure(
            messages.fail_block(
                "计算",
                f"结果超出可表示范围（绝对值上限 {MAX_ABS_RESULT:g}）",
                next_steps=["缩小输入数值", "分步计算"],
            ),
            "exec_error",
        )

    try:
        formatted = _format_number(value, precision)
    except CalcError as exc:
        return ToolResult.failure(messages.fail_block("计算", str(exc)), "exec_error")

    note = "三角函数按弧度计算。" if any(
        name in expression for name in ("sin", "cos", "tan")
    ) else None
    content = messages.ok_block(
        "计算",
        f"{expression} = {formatted}",
        items=[f"精度：{precision} 位有效数字"],
        note=note,
    )
    return ToolResult.success(
        content,
        data={"expression": expression, "value": value, "precision": precision},
    )


SPEC = ToolSpec(
    name="calculate",
    description=(
        "安全计算数学表达式。支持 + - * / // % **、括号、pi/e/tau，以及 "
        "sqrt、abs、round、min、max、log、exp、sin、cos、tan、floor、ceil、factorial。"
        "三角函数使用弧度制。"
    ),
    parameters=make_object_schema(
        {
            "expression": {
                "type": "string",
                "description": "数学表达式，例如 (12+8)*3、sqrt(144)、sin(pi/2)",
            },
            "precision": {
                "type": "integer",
                "description": "结果的有效数字位数，1-15，默认 10",
                "default": 10,
                "minimum": 1,
                "maximum": 15,
            },
        },
        ["expression"],
    ),
    handler=calculate,
    cli_name="calc",
    cli_help="安全计算数学表达式",
    tags=("math", "local"),
)
