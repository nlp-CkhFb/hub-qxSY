from __future__ import annotations

import json

from tools import registry


def test_all_eight_tools_are_registered():
    names = {spec.name for spec in registry.all_specs()}
    assert names == {
        "calculate",
        "convert_units",
        "datetime_calc",
        "text_stats",
        "regex_extract",
        "get_stock_quote",
        "search_news",
        "get_weather",
    }


def test_openai_schema_shape():
    tools = registry.get_specs(["calculate"])
    assert tools[0]["type"] == "function"
    assert tools[0]["function"]["name"] == "calculate"
    assert tools[0]["function"]["parameters"]["type"] == "object"
    assert tools[0]["function"]["parameters"]["additionalProperties"] is False


def test_missing_required_argument():
    result = registry.dispatch("calculate", {})
    assert not result.ok
    assert result.error_type == "invalid_args"


def test_unknown_argument_and_tool():
    assert registry.dispatch("calculate", {"expression": "2+2", "extra": 1}).error_type == "invalid_args"
    assert registry.dispatch("does_not_exist", {}).error_type == "invalid_args"


def test_enum_validation():
    result = registry.dispatch("datetime_calc", {"operation": "bogus"})
    assert not result.ok
    assert result.error_type == "invalid_args"


def test_mock_stock_quote():
    result = registry.dispatch("get_stock_quote", {"symbol": "600519"}, use_mock=True)
    assert result.ok
    assert "贵州茅台" in result.content


def test_forced_network_failure(monkeypatch):
    monkeypatch.setenv(
        "TOOLS_FORCE_ERROR",
        json.dumps(
            {
                "tool": "get_weather",
                "kind": "timeout",
                "match_args": {"city": "北京"},
                "reason": "模拟超时",
            },
            ensure_ascii=False,
        ),
    )
    result = registry.dispatch("get_weather", {"city": "北京"}, use_mock=True)
    assert not result.ok
    assert result.error_type == "timeout"
    assert "模拟超时" in result.content


def test_dispatch_json():
    assert registry.dispatch_json("calculate", '{"expression": "3*3"}').ok
    assert registry.dispatch_json("calculate", "{not json").error_type == "invalid_args"
