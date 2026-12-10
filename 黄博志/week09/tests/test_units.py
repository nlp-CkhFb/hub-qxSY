from __future__ import annotations

from tools.units import convert_units


def test_km_to_mile():
    result = convert_units(100, "km", "mile")
    assert result.ok
    assert abs(result.data["result"] - 62.137119) < 1e-5
    assert "62.1371" in result.content


def test_celsius_to_fahrenheit():
    result = convert_units(100, "c", "f")
    assert result.ok
    assert abs(result.data["result"] - 212.0) < 1e-9


def test_chinese_aliases():
    result = convert_units(1, "公里", "英里")
    assert result.ok
    assert abs(result.data["result"] - 0.621371) < 1e-5


def test_dimension_mismatch_is_invalid_args():
    result = convert_units(1, "kg", "km")
    assert not result.ok
    assert result.error_type == "invalid_args"
    assert "维度" in result.content


def test_unknown_unit_is_invalid_args():
    result = convert_units(1, "furlong", "m")
    assert not result.ok
    assert result.error_type == "invalid_args"


def test_absolute_zero_is_rejected():
    result = convert_units(-300, "c", "k")
    assert not result.ok
    assert result.error_type == "invalid_args"
    assert "绝对零度" in result.content
