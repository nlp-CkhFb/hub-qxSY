"""A deterministic, rule-based fake model for ``--demo`` and tests.

It is deliberately dumb: the point is to exercise the harness (multi-step tool
calls, observations, final answer) without a network or an API key.
"""

from __future__ import annotations

import json
import re
from typing import Any

from .llm_client import ChatResult


class RuleBasedLLM:
    def __init__(self) -> None:
        self._calls: dict[str, int] = {}

    def _plan(self, question: str) -> list[tuple[str, dict[str, Any]]]:
        q = question
        if "彩票" in q:
            return []
        if "预测" in q and ("股价" in q or "股票" in q):
            return []
        if "先算" in q and "换算" in q:
            return [
                ("calculate", {"expression": "(12+8)*3"}),
                ("convert_units", {"value": 60, "from_unit": "km", "to_unit": "mile"}),
            ]
        if "股价" in q and "新闻" in q:
            return [
                ("get_stock_quote", {"symbol": "600519"}),
                ("search_news", {"keyword": "茅台"}),
            ]
        if "天气" in q and "7 天" in q:
            return [
                ("get_weather", {"city": "北京"}),
                ("datetime_calc", {"operation": "add_days", "date": "2026-12-10", "days": 7}),
            ]
        if "字符数" in q and "提取" in q:
            return [
                ("text_stats", {"text": "订单 A123，订单 B456"}),
                ("regex_extract", {"text": "订单 A123，订单 B456", "pattern": r"[A-Z]\d+"}),
            ]
        if "英里" in q and "乘以" in q:
            return [
                ("convert_units", {"value": 100, "from_unit": "km", "to_unit": "mile"}),
                ("calculate", {"expression": "62.137119*2"}),
            ]
        if "相差几天" in q and "星期几" in q:
            return [
                ("datetime_calc", {"operation": "diff_days", "date": "2026-12-01", "end": "2026-12-10"}),
                ("datetime_calc", {"operation": "weekday", "date": "2026-12-10"}),
            ]
        if "2026-02-30" in q:
            return [("datetime_calc", {"operation": "weekday", "date": "2026-02-30"})]
        if "公里" in q and "公斤" in q:
            return [("convert_units", {"value": 100, "from_unit": "km", "to_unit": "kg"})]
        if "火星" in q:
            return [("get_weather", {"city": "火星"})]
        if "999999" in q:
            return [("get_stock_quote", {"symbol": "999999"})]
        if "正则" in q and "(" in q:
            return [("regex_extract", {"text": "abc", "pattern": "("})]
        if "股票" in question or "茅台" in question or "行情" in question:
            return [("get_stock_quote", {"symbol": "600519"})]
        if "新闻" in question or "资讯" in question:
            return [("search_news", {"keyword": "茅台"})]
        if "天气" in question:
            city = "北京"
            for name in ("上海", "深圳", "广州", "杭州"):
                if name in question:
                    city = name
                    break
            return [("get_weather", {"city": city})]
        if "单位" in question or "公里" in question or "英里" in question:
            return [("convert_units", {"value": 100, "from_unit": "km", "to_unit": "mile"})]
        if "日期" in question or "周几" in question or "星期" in question or "天" in question:
            return [("datetime_calc", {"operation": "add_days", "date": "2026-12-10", "days": 7})]
        if "正则" in question or "提取" in question:
            return [("regex_extract", {"text": "订单 A123，订单 B456", "pattern": r"[A-Z]\d+"})]
        if "文本" in question or "字数" in question:
            return [("text_stats", {"text": "Hello 世界"})]
        if "计算" in question or "算" in question or re.search(r"\d\s*[-+*/]\s*\d", question):
            match = re.search(r"计算\s*([0-9+\-*/(). ]+)", question)
            expression = match.group(1).strip() if match else "(12+8)*3"
            return [("calculate", {"expression": expression})]
        return []

    def _to_cli_command(self, name: str, args: dict[str, Any]) -> str:
        from tools import registry

        spec = registry.get_spec(name)
        if spec is None:
            return name
        parts = [spec.cli_name]
        for key, value in args.items():
            flag = "--" + key.replace("_", "-")
            if isinstance(value, bool):
                if value:
                    parts.append(flag)
                continue
            parts.append(flag)
            parts.append(json.dumps(str(value), ensure_ascii=False) if isinstance(value, str) else str(value))
        return " ".join(parts)

    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None) -> ChatResult:
        user_messages = [m for m in messages if m.get("role") == "user"]
        question = str(user_messages[0].get("content", "")) if user_messages else ""
        tool_messages = [m for m in messages if m.get("role") == "tool"]
        plan = self._plan(question)
        made = self._calls.get(question, 0)

        if made < len(plan):
            name, args = plan[made]
            tool_names = {
                (item.get("function") or {}).get("name")
                for item in (tools or [])
                if isinstance(item, dict)
            }
            if tool_names == {"run_cli"}:
                args = {"command": self._to_cli_command(name, args)}
                name = "run_cli"
            self._calls[question] = made + 1
            return ChatResult(
                content=f"我先调用 {name}。",
                tool_calls=[
                    {
                        "id": f"call_demo_{made + 1}",
                        "type": "function",
                        "function": {
                            "name": name,
                            "arguments": json.dumps(args, ensure_ascii=False),
                        },
                    }
                ],
                finish_reason="tool_calls",
                usage={"prompt": 0, "completion": 0, "total": 0, "cached": 0},
            )

        if tool_messages:
            observations = "\n\n".join(str(m.get("content", "")) for m in tool_messages)
            return ChatResult(
                content=f"根据工具返回：\n{observations}",
                finish_reason="stop",
                usage={"prompt": 0, "completion": 0, "total": 0, "cached": 0},
            )
        return ChatResult(
            content=(
                "这是离线 demo：我无法回答这个问题，没有匹配到演示规则。"
                "可以试试“计算 (12+8)*3”“茅台股价”“北京天气”。"
            ),
            finish_reason="stop",
            usage={"prompt": 0, "completion": 0, "total": 0, "cached": 0},
        )
