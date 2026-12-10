from __future__ import annotations

from tools.datetime_tool import datetime_calc


def test_add_days_crosses_month_and_keeps_weekday():
    result = datetime_calc("add_days", date="2026-12-10", days=7)
    assert result.ok
    assert result.data["result"] == "2026-12-17"
    assert result.data["weekday"] == "星期四"


def test_diff_days():
    result = datetime_calc("diff_days", date="2026-12-01", end="2026-12-10")
    assert result.ok
    assert result.data["days"] == 9


def test_weekday():
    result = datetime_calc("weekday", date="2026-12-10")
    assert result.ok
    assert result.data["weekday"] == "星期四"
    assert "星期四" in result.content


def test_invalid_date_is_invalid_args():
    result = datetime_calc("add_days", date="2026-02-30", days=1)
    assert not result.ok
    assert result.error_type == "invalid_args"


def test_missing_days_is_invalid_args():
    result = datetime_calc("add_days", date="2026-12-10")
    assert not result.ok
    assert result.error_type == "invalid_args"


def test_unknown_operation_is_invalid_args():
    result = datetime_calc("tomorrow")
    assert not result.ok
    assert result.error_type == "invalid_args"
