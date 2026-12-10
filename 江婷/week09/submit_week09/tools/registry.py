"""
工具注册表：一处定义 schema，三处（Function Call / CLI / MCP）共用。

为什么集中在一处：
  三种接入方式如果各写一份工具定义，就会出现工具名漂移。
  工具名、参数名、返回结构在这里定一次，之后三种包装只是「怎么暴露出去」。

工具描述（description）是写给模型看的：模型完全靠它决定调哪个工具。
"""

from . import calculator
from . import mock_store

# ---------------------------------------------------------------- 工具实现

TOOL_IMPLS = {
    "add": calculator.add,
    "subtract": calculator.subtract,
    "multiply": calculator.multiply,
    "divide": calculator.divide,
    "power": calculator.power,
    "sqrt": calculator.sqrt,
}

# ---------------------------------------------------------------- Schema 定义

TOOL_SPECS = [
    {
        "type": "function",
        "function": {
            "name": "add",
            "description": "计算两个数的和。用于「A 加 B」「A 加 B 等于多少」这类问题。",
            "parameters": {
                "type": "object",
                "properties": {
                    "a": {"type": "number", "description": "第一个加数"},
                    "b": {"type": "number", "description": "第二个加数"},
                },
                "required": ["a", "b"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "subtract",
            "description": "计算两个数的差（a - b）。用于「A 减 B」「A 减去 B 是多少」。",
            "parameters": {
                "type": "object",
                "properties": {
                    "a": {"type": "number", "description": "被减数"},
                    "b": {"type": "number", "description": "减数"},
                },
                "required": ["a", "b"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "multiply",
            "description": "计算两个数的乘积。用于「A 乘 B」「A 乘以 B」「A 的 B 倍」。",
            "parameters": {
                "type": "object",
                "properties": {
                    "a": {"type": "number", "description": "第一个因数"},
                    "b": {"type": "number", "description": "第二个因数"},
                },
                "required": ["a", "b"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "divide",
            "description": "计算 a 除以 b。用于「A 除以 B」「A 除 B」「A / B」。注意除数不能为 0，为 0 会返回失败。",
            "parameters": {
                "type": "object",
                "properties": {
                    "a": {"type": "number", "description": "被除数"},
                    "b": {"type": "number", "description": "除数，不能为 0"},
                },
                "required": ["a", "b"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "power",
            "description": "计算底数的指数次幂（base 的 exponent 次方）。用于「2 的 10 次方」「3 的平方」。"
                           "负数开偶数次方在实数范围内无解，会返回失败。",
            "parameters": {
                "type": "object",
                "properties": {
                    "base": {"type": "number", "description": "底数"},
                    "exponent": {"type": "number", "description": "指数"},
                },
                "required": ["base", "exponent"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "sqrt",
            "description": "计算一个非负数的平方根。用于「根号 16」「16 开平方」。负数在实数范围内无解，会返回失败。",
            "parameters": {
                "type": "object",
                "properties": {
                    "value": {"type": "number", "description": "被开方数，必须非负"},
                },
                "required": ["value"],
            },
        },
    },
]

TOOL_NAMES = [s["function"]["name"] for s in TOOL_SPECS]


def get_specs(names: list[str] | None = None) -> list[dict]:
    """取工具的 schema。传 names 可以只暴露一部分。"""
    if not names:
        return TOOL_SPECS
    wanted = set(names)
    return [s for s in TOOL_SPECS if s["function"]["name"] in wanted]


def get_python_schema() -> list[dict]:
    """CLI 模式用：只要参数名和是否必填，不需要 OpenAI 的 type/function 包装。"""
    out = []
    for s in TOOL_SPECS:
        fn = s["function"]
        out.append({
            "name": fn["name"],
            "description": fn["description"],
            "params": fn["parameters"]["properties"],
            "required": fn["parameters"].get("required", []),
        })
    return out


def dispatch(name: str, args: dict) -> dict:
    """
    执行一个工具。永远不抛异常——失败也要变成结构化结果，
    否则一次错误就把整条 Agent 循环打断。

    计算器是纯本地运算，不需要回放样例。mock 模式下只查失败注入
    （L3 评测要求失败是确定的），没命中就直接算。
    """
    impl = TOOL_IMPLS.get(name)
    if impl is None:
        return {"ok": False, "content": f"没有名为 {name} 的工具",
                "error_type": "exec_error", "latency_ms": 0, "data": None}

    if mock_store.enabled():
        forced = mock_store.forced_result(name, args)
        if forced is not None:
            return forced

    try:
        return impl(**args)
    except TypeError as e:
        return {"ok": False, "content": f"参数不匹配：{e}",
                "error_type": "exec_error", "latency_ms": 0, "data": None}
    except Exception as e:  # 兜底，保证循环不断
        return {"ok": False, "content": f"工具执行异常：{type(e).__name__}: {e}",
                "error_type": "exec_error", "latency_ms": 0, "data": None}
