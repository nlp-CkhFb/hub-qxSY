"""计算器工具示例：
本地计算（仅标准库）：
    python calculator_tool_example.py --expression "(12.5 + 7.5) * 3"
模型调用（先安装 openai，再设置 LLM_API_KEY / LLM_BASE_URL / LLM_MODEL）：
    python calculator_tool_example.py "计算 (12.5 + 7.5) * 3"
DeepSeek 的命名工具强制调用需关闭思考模式，可增加 --disable-thinking。
"""
import argparse
import ast
import json
import operator
import os
import re
import sys
from decimal import (
    Context, Decimal, DecimalException, DivisionByZero, InvalidOperation,
    Overflow, ROUND_HALF_EVEN, Underflow, localcontext,
)
MAX_LENGTH = 200
MAX_NODES = 100
MAX_DEPTH = 20
MAX_EXPONENT = 1000
MAX_VALUE = Decimal("1e100")
MIN_VALUE = Decimal("1e-100")
PRECISION = 28
TOOL = {
    "type": "function",
    "function": {
        "name": "calculator",
        "description": (
            "计算数学表达式。需要得出具体数值时使用。"
            "支持 +、-、*、/、括号、整数幂 **、小数及正负号。"
            "例如 (12.5 + 7.5) * 3。百分比先写成除以 100；幂使用 **。"
            "使用 28 位有效数字，结果以十进制字符串返回。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "expression": {
                    "type": "string",
                    "description": "只包含数字和支持运算符的数学表达式，最长 200 字符。",
                    "minLength": 1,
                    "maxLength": MAX_LENGTH,
                },
            },
            "required": ["expression"],
            "additionalProperties": False,
        },
    },
}
SYSTEM_PROMPT = """你是一个计算助手。
所有需要得到具体数值的计算都必须调用 calculator，不得用心算替代工具。
将用户的问题转换为正确的表达式，保留题意、括号与单位换算关系。
表达式中幂使用 **，百分数 x% 写成 (x / 100)。
以工具返回的 result 为计算依据，再用自然语言解释结果。
工具出错时可以修正格式后重试；不要为了得到成功结果而改变原题。
除零、范围超限等无法完成的计算必须如实说明，不能编造结果。
缺少条件时应说明缺少的信息。十进制计算采用 28 位有效数字与四舍六入五成双。
"""
class CalculationError(Exception):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code
def failure(code, message):
    return {"ok": False, "error": {"code": code, "message": message}}
def checked(value):
    magnitude = value.copy_abs()
    if (not value.is_finite() or magnitude > MAX_VALUE
            or (value != 0 and magnitude < MIN_VALUE)):
        raise CalculationError(
            "RESULT_OUT_OF_RANGE", "非零数的绝对值必须介于 1e-100 与 1e100 之间。"
        )
    return value
def calculator(expression):
    """以 AST 白名单解释表达式；不执行 Python 代码。"""
    if not isinstance(expression, str):
        return failure("INVALID_ARGUMENTS", "expression 必须是字符串。")
    if not expression.strip() or len(expression) > MAX_LENGTH:
        return failure("INVALID_ARGUMENTS", "表达式必须为 1 至 200 字符。")
    expression = expression.strip()
    if not re.fullmatch(r"[0-9eE+\-*/(). \t\r\n]+", expression):
        return failure("UNSUPPORTED_EXPRESSION", "只允许数字与 + - * / ** ( )。")
    try:
        tree = ast.parse(expression, mode="eval")
        if sum(1 for _ in ast.walk(tree)) > MAX_NODES:
            raise CalculationError("TOO_COMPLEX", "表达式节点过多。")
        def visit(node, depth=0):
            if depth > MAX_DEPTH:
                raise CalculationError("TOO_COMPLEX", "表达式嵌套过深。")
            if isinstance(node, ast.Constant) and type(node.value) in (int, float):
                # 读取原始数字文本，避免先转成二进制 float 后丢失十进制精度。
                token = ast.get_source_segment(expression, node)
                return checked(Decimal(token))
            if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
                value = visit(node.operand, depth + 1)
                return checked(value if isinstance(node.op, ast.UAdd) else value.copy_negate())
            if isinstance(node, ast.BinOp):
                operations = {
                    ast.Add: operator.add, ast.Sub: operator.sub,
                    ast.Mult: operator.mul, ast.Div: operator.truediv,
                }
                if type(node.op) not in operations and not isinstance(node.op, ast.Pow):
                    raise CalculationError("UNSUPPORTED_EXPRESSION", "不支持该运算符。")
                left = visit(node.left, depth + 1)
                right = visit(node.right, depth + 1)
                if isinstance(node.op, ast.Pow):
                    if right != right.to_integral_value() or right.copy_abs() > MAX_EXPONENT:
                        raise CalculationError("INVALID_EXPONENT", "幂的指数必须是 -1000 至 1000 的整数。")
                    if left == 0 and right < 0:
                        raise DivisionByZero
                    return checked(left ** int(right))
                if isinstance(node.op, ast.Div) and right == 0:
                    raise DivisionByZero
                return checked(operations[type(node.op)](left, right))
            raise CalculationError("UNSUPPORTED_EXPRESSION", "不允许函数、变量、属性或其他语法。")
        with localcontext(Context(
            prec=PRECISION, rounding=ROUND_HALF_EVEN, Emax=1000, Emin=-1000,
            traps=[InvalidOperation, DivisionByZero, Overflow, Underflow],
        )):
            value = checked(+visit(tree.body))
            result = format(value, "f") if value else "0"
            if "." in result:
                result = result.rstrip("0").rstrip(".")
        return {"ok": True, "expression": expression, "result": result,
                "precision": PRECISION}
    except CalculationError as error:
        return failure(error.code, str(error))
    except (DivisionByZero, ZeroDivisionError):
        return failure("DIVISION_BY_ZERO", "除数不能为零，零也不能取负整数幂。")
    except (Overflow, Underflow):
        return failure("RESULT_OUT_OF_RANGE", "计算结果超出允许范围。")
    except (SyntaxError, RecursionError):
        return failure("INVALID_EXPRESSION", "表达式语法错误或过于复杂。")
    except DecimalException:
        return failure("MATH_ERROR", "无效的十进制运算，例如 0**0。")
def execute_tool(name, raw_arguments):
    """工具名与参数都由执行器校验，不能把模型输出当作可信代码。"""
    if name != "calculator":
        return failure("UNKNOWN_TOOL", "未注册的工具。")
    if not isinstance(raw_arguments, str) or len(raw_arguments) > 4096:
        return failure("INVALID_ARGUMENTS", "工具参数必须是有长度限制的 JSON 字符串。")
    try:
        arguments = json.loads(raw_arguments)
    except (json.JSONDecodeError, RecursionError):
        return failure("INVALID_ARGUMENTS", "工具参数不是有效 JSON。")
    if not isinstance(arguments, dict) or set(arguments) != {"expression"}:
        return failure("INVALID_ARGUMENTS", "参数必须仅包含 expression。")
    return calculator(arguments["expression"])
def run_calculation(client, model, question, *, disable_thinking=False, max_rounds=6):
    """用于条件齐全的计算任务；首轮强制 calculator，后续允许继续计算或回答。"""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    options = {"extra_body": {"thinking": {"type": "disabled"}}} if disable_thinking else {}
    last_results = []
    for round_index in range(max_rounds):
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            tools=[TOOL],
            tool_choice=(
                {"type": "function", "function": {"name": "calculator"}}
                if round_index == 0 else "auto"
            ),
            **options,
        )
        choice = response.choices[0]
        if choice.finish_reason not in ("stop", "tool_calls"):
            raise RuntimeError(f"模型响应未完成：{choice.finish_reason}")
        message = choice.message
        calls = message.tool_calls or []
        if not calls:
            if round_index == 0:
                raise RuntimeError("模型没有执行首轮强制工具调用，请检查接口支持情况。")
            errors = [result["error"] for result in last_results if not result["ok"]]
            if errors:
                return "计算未完成：" + "；".join(
                    f"{error['code']}：{error['message']}" for error in errors
                )
            if not message.content:
                raise RuntimeError("模型未返回有效回答。")
            return message.content
        if len(calls) > 4:
            raise RuntimeError("单轮工具调用超过 4 次。")
        if round_index == 0 and not any(call.function.name == "calculator" for call in calls):
            raise RuntimeError("模型未调用指定的 calculator。")
        # 保留模型发出的调用及其 ID，然后逐个追加对应的工具结果。
        messages.append(message.model_dump(exclude_none=True))
        last_results = []
        for call in calls:
            result = execute_tool(call.function.name, call.function.arguments)
            last_results.append(result)
            print(json.dumps({"tool": call.function.name, "arguments": call.function.arguments,
                              "result": result}, ensure_ascii=False), file=sys.stderr)
            messages.append({
                "role": "tool", "tool_call_id": call.id,
                "content": json.dumps(result, ensure_ascii=False),
            })
    raise RuntimeError(f"达到 {max_rounds} 轮调用上限，停止任务；没有生成最终答案。")
def main():
    parser = argparse.ArgumentParser(description="安全计算器与大模型工具调用示例")
    parser.add_argument("question", nargs="?", help="条件齐全的自然语言计算问题")
    parser.add_argument("--expression", help="直接计算表达式，不调用模型")
    parser.add_argument("--disable-thinking", action="store_true", help="发送 DeepSeek 的关闭思考模式参数")
    args = parser.parse_args()
    if args.expression is not None:
        print(json.dumps(calculator(args.expression), ensure_ascii=False, indent=2))
        return
    if not args.question:
        parser.error("请提供计算问题，或使用 --expression 进行本地计算。")
    names = ("LLM_API_KEY", "LLM_BASE_URL", "LLM_MODEL")
    if any(not os.getenv(name) for name in names):
        parser.error("请设置 LLM_API_KEY、LLM_BASE_URL 和 LLM_MODEL。")
    try:
        from openai import OpenAI
    except ImportError:
        parser.error("模型接入需要先运行 python -m pip install openai。")
    client = OpenAI(api_key=os.environ["LLM_API_KEY"], base_url=os.environ["LLM_BASE_URL"],
                    timeout=30.0, max_retries=0)
    answer = run_calculation(client, os.environ["LLM_MODEL"], args.question,
                             disable_thinking=args.disable_thinking)
    print(answer)
if __name__ == "__main__":
    main()
