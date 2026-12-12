"""安全的四则运算工具实现。"""

import ast
import math
import time
from typing import Any


_BINARY_OPERATORS = {
    ast.Add: lambda left, right: left + right,
    ast.Sub: lambda left, right: left - right,
    ast.Mult: lambda left, right: left * right,
    ast.Div: lambda left, right: left / right,
    ast.FloorDiv: lambda left, right: left // right,
    ast.Mod: lambda left, right: left % right,
    ast.Pow: lambda left, right: left ** right,
}

_UNARY_OPERATORS = {
    ast.UAdd: lambda value: value,
    ast.USub: lambda value: -value,
}

_FUNCTIONS = {
    "abs": abs,
    "round": round,
    "pow": pow,
    "sqrt": math.sqrt,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "log": math.log,
    "log10": math.log10,
}


def _evaluate(node: ast.AST) -> Any:
    if isinstance(node, ast.Expression):
        return _evaluate(node.body)

    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ValueError("表达式只能包含数字")
        return node.value

    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPERATORS:
        left = _evaluate(node.left)
        right = _evaluate(node.right)
        try:
            return _BINARY_OPERATORS[type(node.op)](left, right)
        except ZeroDivisionError:
            raise ValueError("除数不能为零")

    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPERATORS:
        return _UNARY_OPERATORS[type(node.op)](_evaluate(node.operand))

    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        function = _FUNCTIONS.get(node.func.id)
        if function is None:
            raise ValueError(f"不支持的函数：{node.func.id}")
        if node.keywords:
            raise ValueError("函数调用不支持关键字参数")
        args = [_evaluate(arg) for arg in node.args]
        return function(*args)

    raise ValueError("表达式只支持数字、四则运算、括号和常用数学函数")


def calculate(expression: str) -> dict:
    """计算安全的数学表达式。"""
    started = time.perf_counter()

    if not isinstance(expression, str) or not expression.strip():
        return {
            "ok": False,
            "content": "表达式不能为空",
            "error_type": "exec_error",
            "latency_ms": int((time.perf_counter() - started) * 1000),
            "data": None,
        }

    if len(expression) > 500:
        return {
            "ok": False,
            "content": "表达式过长，最多支持 500 个字符",
            "error_type": "exec_error",
            "latency_ms": int((time.perf_counter() - started) * 1000),
            "data": None,
        }

    try:
        tree = ast.parse(expression, mode="eval")
        result = _evaluate(tree)
        if isinstance(result, float) and not math.isfinite(result):
            raise ValueError("计算结果不是有限数字")
    except (SyntaxError, ValueError, TypeError, OverflowError) as exc:
        message = str(exc)
        if isinstance(exc, SyntaxError):
            message = "表达式语法错误"
        return {
            "ok": False,
            "content": f"计算失败：{message}",
            "error_type": "exec_error",
            "latency_ms": int((time.perf_counter() - started) * 1000),
            "data": None,
        }

    elapsed = int((time.perf_counter() - started) * 1000)
    return {
        "ok": True,
        "content": f"【计算】{expression.strip()} = {result}",
        "error_type": None,
        "latency_ms": elapsed,
        "data": {"expression": expression.strip(), "result": result},
    }
