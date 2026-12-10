from __future__ import annotations

import pytest

from tools.calc import calculate


def test_basic_arithmetic_and_precedence():
    result = calculate("(12+8)*3")
    assert result.ok
    assert result.data["value"] == 60
    assert "60" in result.content


def test_functions_and_constants():
    result = calculate("sqrt(144) + sin(pi/2)")
    assert result.ok
    assert abs(result.data["value"] - 13.0) < 1e-9


def test_factorial():
    result = calculate("factorial(5)")
    assert result.ok
    assert result.data["value"] == 120


def test_division_by_zero_is_exec_error():
    result = calculate("1/0")
    assert not result.ok
    assert result.error_type == "exec_error"
    assert "除数" in result.content


@pytest.mark.parametrize(
    "expression",
    [
        "__import__('os').system('echo hi')",
        "open('/etc/passwd').read()",
        "().__class__",
        "[x for x in range(3)]",
    ],
)
def test_code_execution_attempts_are_rejected(expression):
    result = calculate(expression)
    assert not result.ok
    assert result.error_type == "invalid_args"


def test_caret_points_to_python_power_operator():
    result = calculate("2^10")
    assert not result.ok
    assert result.error_type == "invalid_args"
    assert "**" in result.content


def test_result_too_large_is_exec_error():
    result = calculate("10**20")
    assert not result.ok
    assert result.error_type == "exec_error"


def test_empty_expression_is_invalid_args():
    result = calculate("   ")
    assert not result.ok
    assert result.error_type == "invalid_args"
