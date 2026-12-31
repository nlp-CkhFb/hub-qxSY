import json
from openai import OpenAI

from tools.skill_tool import read_skill
from tools.market_tools import (
    tool_market_review,
    tool_tail_market_scan,
    tool_ladder_and_weak_to_strong,
)
from tools.stock_tools import (
    tool_check_risks,
    tool_position_advisor,
)
from common.metrics import tool_analyze_technical

# 当前会话 API Key（与主模型共用同一个 DeepSeek Key）
_CURRENT_API_KEY = ""
_SUB_TOTAL_TOKENS = 0


def set_current_api_key(key: str):
    global _CURRENT_API_KEY
    _CURRENT_API_KEY = key or ""


def get_sub_total_tokens() -> int:
    return _SUB_TOTAL_TOKENS


def reset_sub_total_tokens():
    global _SUB_TOTAL_TOKENS
    _SUB_TOTAL_TOKENS = 0


# 子代理白名单：每个角色只允许读自己的技能 + 调自己的工具
# 注意：不包含 tool_dispatch_subagent / read_skill，天然禁止子代理再派发或乱读技能
SUBAGENT_CONFIG = {
    "market_review": {
        "skill": "market_review_next_day",
        "tools": ["tool_market_review"],
        "system": (
            "你是大盘复盘与次日情景子分析师。"
            "只基于 tool_market_review 数据，用条件情景（高开/低开/先抑后扬/放量缩量）给主 Agent 返回精简结论，"
            "不要写长篇，不要编造数据。"
        ),
    },
    "tail_scan": {
        "skill": "tail_market_selection",
        "tools": ["tool_tail_market_scan"],
        "system": (
            "你是尾盘选股子分析师。只基于 tool_tail_market_scan 返回候选和纪律提示，"
            "严禁编造；无数据就如实说无数据；注明仅观察、不追高。"
        ),
    },
    "ladder_emotion": {
        "skill": "ladder_rotation_weak_to_strong",
        "tools": ["tool_ladder_and_weak_to_strong"],
        "system": (
            "你是短线情绪与连板梯队的子分析师。"
            "基于梯队、晋级率、板块轮动给精简结论；弱转强只做观察提醒，禁止建议新手重仓接力。"
        ),
    },
    "position_t": {
        "skill": "position_add_and_t",
        "tools": ["tool_position_advisor"],
        "system": (
            "你是持仓加仓/做T纪律子教练。"
            "严格按成本价、当前仓位、可用底仓和止损纪律审查，给出明确结论；"
            "务必强调 A 股 T+1 必须有底仓才能做T。"
        ),
    },
    "risk_scan": {
        "skill": "announcement_risk_scan",
        "tools": ["tool_check_risks"],
        "system": (
            "你是公告排雷子分析师。只基于 tool_check_risks，"
            "发现风险置顶警告；没风险如实说；不得凭记忆编造公告。"
        ),
    },
    "tech_scan": {
        "skill": "distribution_or_accumulation",
        "tools": ["tool_analyze_technical"],
        "system": (
            "你是技术面子分析师。"
            "只基于 tool_analyze_technical 的量比、MACD、MA5状态、缺口等判断吸筹/出货/走弱，"
            "给明确结论和依据，不写废话。"
        ),
    },
}


def _sub_tools_schema(allowed_names):
    """从主 registry 里筛子代理允许的工具 schema"""
    from agent.registry import tools_schema
    return [t for t in tools_schema if t["function"]["name"] in allowed_names]


def dispatch_subagent(
    name: str,
    task: str,
    is_subagent: bool = False,
    max_steps: int = 3,
    model: str = "deepseek-chat",
) -> str:
    """
    主 Agent 通过 tool_dispatch_subagent 调用本函数。
    - name: 子代理角色名
    - task: 交给子代理的具体任务与参数（如股票代码、成本价、仓位等）
    - is_subagent: 防止子代理递归派发
    """
    global _SUB_TOTAL_TOKENS

    if is_subagent:
        return "禁止：子代理不允许再次派发子代理。"
    if not _CURRENT_API_KEY:
        return "未注入 API Key，无法派发子代理。"
    print(f"[SUBAGENT] 派发 -> name={name}, task={task[:80]}")
    cfg = SUBAGENT_CONFIG.get(name)
    if not cfg:
        return f"未知子代理：{name}。可用：{', '.join(SUBAGENT_CONFIG.keys())}"

    client = OpenAI(api_key=_CURRENT_API_KEY, base_url="https://api.deepseek.com")

    # 子代理自己加载专属技能手册，不需要再调 read_skill
    skill_text = read_skill(cfg["skill"])

    sub_system = f"""{cfg['system']}

你是隔离运行的子代理：
- 禁止再次派发子代理；
- 只能调用白名单工具；
- 必须基于工具返回的数据；
- 最后只输出给主 Agent 的精简结论（不超过300字），不要输出冗长原始数据。

【你的专属技能手册】
{skill_text[:3500]}
"""

    messages = [
        {"role": "system", "content": sub_system},
        {"role": "user", "content": task},
    ]

    allowed_tools = cfg["tools"]
    sub_schema = _sub_tools_schema(allowed_tools)

    for step in range(max_steps):
        resp = client.chat.completions.create(
            model=model,
            messages=messages,
            tools=sub_schema if sub_schema else None,
        )
        msg_obj = resp.choices[0].message
        messages.append(msg_obj)

        if hasattr(resp, "usage") and resp.usage:
            _SUB_TOTAL_TOKENS += (
                resp.usage.prompt_tokens + resp.usage.completion_tokens
            )

        if not msg_obj.tool_calls:
            return msg_obj.content or "子代理未返回内容。"

        for tc in msg_obj.tool_calls:
            fn = tc.function.name
            if fn not in allowed_tools:
                res = f"工具 {fn} 不在该子代理白名单内，禁止调用。"
            else:
                try:
                    args = json.loads(tc.function.arguments)
                    res = TOOL_FUNCS[fn](**args)
                except Exception as e:
                    res = f"子代理工具执行失败: {e}"

            messages.append({
                "role": "tool",
                "tool_call_id": tc.id,
                "content": str(res),
            })

    return "子代理达到最大步数仍未收尾，返回空结论。"


# 子代理内部使用的函数映射（只包含白名单里的真实工具）
TOOL_FUNCS = {
    "tool_market_review": tool_market_review,
    "tool_tail_market_scan": tool_tail_market_scan,
    "tool_ladder_and_weak_to_strong": tool_ladder_and_weak_to_strong,
    "tool_position_advisor": tool_position_advisor,
    "tool_check_risks": tool_check_risks,
    "tool_analyze_technical": tool_analyze_technical,
}