"""Rule-based judging: no LLM judge, no hidden string matching.

A case passes only when the tool trace, the answer constraints, and (when
present) the numeric value all agree.  Traceability is scored separately: a
correct answer that cannot be found in any observation is suspicious even if
the final number happens to be right.
"""

from __future__ import annotations

import json
import re
import shlex
from pathlib import Path
from typing import Any

_NUMBER_RE = re.compile(r"-?\d+(?:\.\d+)?")

# CLI 模式下模型只看到 run_cli，评测时还原成它实际调用的工具名。
CLI_TO_TOOL = {
    "calc": "calculate",
    "convert": "convert_units",
    "date": "datetime_calc",
    "text": "text_stats",
    "regex": "regex_extract",
    "quote": "get_stock_quote",
    "news": "search_news",
    "weather": "get_weather",
}


def _tool_name(step: Any) -> str:
    if step.tool != "run_cli":
        return step.tool
    command = ""
    if isinstance(step.args, dict):
        command = str(step.args.get("command") or "")
    try:
        parts = shlex.split(command)
    except ValueError:
        parts = command.split()
    return CLI_TO_TOOL.get(parts[0], "run_cli") if parts else "run_cli"


def _flat(text: Any) -> str:
    return re.sub(r"\s+", " ", str(text)).strip()


def _numbers(text: str) -> list[float]:
    values: list[float] = []
    for raw in _NUMBER_RE.findall(text):
        try:
            values.append(float(raw))
        except ValueError:
            continue
    return values


def _subsequence(expected: list[str], actual: list[str]) -> bool:
    index = 0
    for name in actual:
        if index < len(expected) and name == expected[index]:
            index += 1
    return index == len(expected)


def _number_in_text(text: str, value: float, tolerance: float) -> bool:
    return any(abs(number - value) <= tolerance + 1e-9 for number in _numbers(text))


def _trace_ok(case: dict[str, Any], observations: str, answer: str) -> bool:
    trace = case.get("trace") or []
    if not trace:
        return True
    if case.get("allow_derived"):
        return True
    tolerance = float(case.get("tolerance", 0) or 0)
    for item in trace:
        if isinstance(item, (int, float)) and not isinstance(item, bool):
            if not _number_in_text(observations, float(item), tolerance):
                return False
        else:
            if _flat(item).lower() not in observations.lower():
                return False
    return True


def evaluate_case(case: dict[str, Any], trajectory: Any) -> dict[str, Any]:
    reasons: list[str] = []
    actual_tools = [_tool_name(step) for step in trajectory.steps]
    expected_tools = list(case.get("expected_tools") or [])
    allow_no_tool = bool(case.get("allow_no_tool"))

    if allow_no_tool:
        tool_ok = True
    elif expected_tools:
        tool_ok = _subsequence(expected_tools, actual_tools)
    else:
        tool_ok = not actual_tools
    if not tool_ok:
        reasons.append(f"工具序列不符：期望 {expected_tools}，实际 {actual_tools}")

    if case.get("require_error"):
        error_types = list(case.get("error_types") or [])
        matched = any(
            (not step.ok) and (not error_types or step.error_type in error_types)
            for step in trajectory.steps
        )
        if not matched:
            reasons.append(f"没有出现期望的工具失败：{error_types or '任意错误'}")

    max_steps = case.get("max_steps")
    if max_steps is not None:
        # run_agent 的 max_steps 是“工具轮数”，同一轮可能并行多个 tool_call。
        round_count = max((step.step for step in trajectory.steps), default=0)
        if round_count > int(max_steps):
            reasons.append(f"轮数超限：{round_count} > {max_steps}")

    answer = trajectory.final_answer or ""
    for needle in case.get("answer_contains") or []:
        if _flat(needle).lower() not in _flat(answer).lower():
            reasons.append(f"答案缺少：{needle!r}")
    any_of = case.get("answer_contains_any") or []
    if any_of and not any(_flat(item).lower() in _flat(answer).lower() for item in any_of):
        reasons.append(f"答案缺少任一关键词：{any_of}")
    for forbidden in case.get("answer_forbidden") or []:
        if _flat(forbidden).lower() in _flat(answer).lower():
            reasons.append(f"答案出现禁用词：{forbidden!r}")

    expected_value = case.get("expected_value")
    if expected_value is not None:
        tolerance = float(case.get("tolerance", 0) or 0)
        if not _number_in_text(answer, float(expected_value), tolerance):
            reasons.append(f"答案数值不符：期望 {expected_value} ± {tolerance}")

    observations = "\n".join(step.observation for step in trajectory.steps)
    traceable = bool(case.get("trace"))
    traced = _trace_ok(case, observations, answer)

    return {
        "id": case.get("id", ""),
        "level": case.get("level", ""),
        "passed": not reasons,
        "reasons": reasons,
        "tools": actual_tools,
        "steps": len(trajectory.steps),
        "answer": answer,
        "tokens": trajectory.total_tokens.get("total", 0),
        "traceable": traceable,
        "traced": traced,
        "note": case.get("note", ""),
    }


def summarize(results: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(results)
    passed = sum(1 for item in results if item["passed"])
    levels: dict[str, dict[str, Any]] = {}
    for level in ("L1", "L2", "L3", "L4"):
        subset = [item for item in results if item["level"] == level]
        levels[level] = {
            "total": len(subset),
            "passed": sum(1 for item in subset if item["passed"]),
        }

    l1 = levels["L1"]
    l2 = levels["L2"]
    l3 = levels["L3"]
    l4 = levels["L4"]
    basic_total = l1["total"] + l2["total"]
    reliable_total = l3["total"] + l4["total"]
    basic = (l1["passed"] + l2["passed"]) / basic_total * 100 if basic_total else 0.0
    reliable = (l3["passed"] + l4["passed"]) / reliable_total * 100 if reliable_total else 0.0
    traceable = [item for item in results if item["traceable"]]
    traced = sum(1 for item in traceable if item["traced"])
    trace_rate = traced / len(traceable) * 100 if traceable else 0.0

    return {
        "total": total,
        "passed": passed,
        "overall_score": round(passed / total * 100, 2) if total else 0.0,
        "basic_score": round(basic, 2),
        "reliability_score": round(reliable, 2),
        "traceability_score": round(trace_rate, 2),
        "avg_steps": round(sum(item["steps"] for item in results) / total, 2) if total else 0.0,
        "levels": levels,
    }


def load_cases(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, list):
        raise ValueError("cases 文件必须是 JSON 数组")
    return data


def write_markdown(results: list[dict[str, Any]], summary: dict[str, Any], path: str | Path) -> None:
    lines = [
        "# week09 评测结果",
        "",
        f"- 通过：{summary['passed']}/{summary['total']}（{summary['overall_score']}%）",
        f"- 基础分 L1+L2：{summary['basic_score']}%",
        f"- 可靠分 L3+L4：{summary['reliability_score']}%",
        f"- 溯源率：{summary['traceability_score']}%",
        f"- 平均步数：{summary['avg_steps']}",
        "",
        "| 用例 | 级别 | 结果 | 工具 | 步数 | 原因 |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for item in results:
        tools = ", ".join(item["tools"]) or "-"
        reasons = "；".join(item["reasons"]) or "-"
        reasons = reasons.replace("|", "\\|")
        result = "PASS" if item["passed"] else "FAIL"
        lines.append(f"| {item['id']} | {item['level']} | {result} | {tools} | {item['steps']} | {reasons} |")
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")
