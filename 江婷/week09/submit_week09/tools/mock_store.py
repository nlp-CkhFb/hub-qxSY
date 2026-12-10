"""
离线支撑层 —— 计算器版。

老师原版这一层做的是「联网响应回放 + 失败注入」，因为行情接口随网络抖动，
评测必须走确定的样例。计算器是纯本地运算，不存在网络抖动，所以：
  - 回放样例（fixtures.json）整个砍掉，直接算，结果天然确定；
  - 只保留失败注入，供 L3「失败·恢复」评测用——让「除数为 0」这类失败
    在确定的那一次调用里发生，而不是靠碰巧。

对外接口（enabled / lookup / forced_result / set_force_error / describe）
保持不变，registry.py 调用方式不用改。
"""

import json
import os

from . import messages

# 失败注入状态同时写进环境变量：CLI 模式把工具放在子进程里执行，
# 父进程设置的模块级变量在子进程里不存在，必须靠环境变量带过去。
_force: dict | None = None
_FORCE_ENV = "TOOLS_FORCE_ERROR"

TOOL_TAG = {
    "add": "加法",
    "subtract": "减法",
    "multiply": "乘法",
    "divide": "除法",
    "power": "乘方",
    "sqrt": "开方",
}


def enabled() -> bool:
    return os.getenv("TOOLS_MOCK", "").strip().lower() in {"1", "true", "yes", "on"}


def lookup(tool: str, args: dict) -> dict | None:
    """计算器无需样例回放，永远返回 None。保留接口只为兼容旧调用。"""
    return None


def describe() -> str:
    return "计算器：本地运算，无回放样例；仅保留失败注入"


def set_force_error(spec: dict | None) -> None:
    """
    spec = {"tool": "...", "kind": "empty|exec_error|timeout", "match_args": {...}}
    match_args 可选：只让参数匹配的调用失败，用于「先算 A 再算 B」里只弄坏 A。
    """
    global _force
    _force = spec
    if spec:
        os.environ[_FORCE_ENV] = json.dumps(spec, ensure_ascii=False)
    else:
        os.environ.pop(_FORCE_ENV, None)


def _current_force() -> dict | None:
    if _force is not None:
        return _force
    raw = os.environ.get(_FORCE_ENV, "").strip()
    if not raw:
        return None
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return None


def forced_result(tool: str, args: dict | None = None) -> dict | None:
    """如果当前题要求这个工具失败，返回构造好的失败结果。"""
    force = _current_force()
    if not force or force.get("tool") != tool:
        return None

    match = force.get("match_args") or {}
    if match:
        actual = args or {}
        if not all(str(actual.get(k)) == str(v) for k, v in match.items()):
            return None

    tag = TOOL_TAG.get(tool, tool)
    kind = force.get("kind", "exec_error")

    if kind == "empty":
        content = messages.empty_block(
            tag, f"{tag}运算的结果",
            reasons=["本次被设置为无结果"],
            next_steps=[
                "换一组参数重试",
                "仍无结果就如实告知用户",
                "不要自己编一个数字",
            ],
        )
        return {"ok": False, "content": content, "error_type": "empty",
                "latency_ms": 0, "data": None, "mock": True, "forced": True}

    if kind == "timeout":
        content = messages.fail_block(
            tag, "计算超时（注入的失败，用于评测）。",
            next_steps=[
                "重试一次",
                "仍失败就如实说明当前算不出来",
                "不要凭记忆给出结果",
            ],
        )
        return {"ok": False, "content": content, "error_type": "timeout",
                "latency_ms": 5000, "data": None, "mock": True, "forced": True}

    content = messages.fail_block(
        tag, "计算工具本次返回错误（注入的失败，用于评测）。",
        next_steps=[
            "重试一次",
            "换一个工具或用别的参数试试",
            "仍失败就如实说明当前算不出来",
        ],
    )
    return {"ok": False, "content": content, "error_type": "exec_error",
            "latency_ms": 0, "data": None, "mock": True, "forced": True}
