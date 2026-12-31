from common.metrics import tool_analyze_technical
from tools.skill_tool import read_skill
from tools.stock_tools import (
    tool_check_risks,
    tool_position_advisor,
)
from tools.market_tools import (
    tool_auction_stocks,
    tool_market_review,
    tool_tail_market_scan,
    tool_ladder_and_weak_to_strong,
)
from agent.subagent import dispatch_subagent

tools_schema = [
    {
        "type": "function",
        "function": {
            "name": "tool_analyze_technical",
            "description": "获取当前个股技术面、买卖区间、MACD、量比、止损止盈。",
            "parameters": {
                "type": "object",
                "properties": {
                    "symbol": {"type": "string"},
                    "is_index": {"type": "boolean"}
                },
                "required": ["symbol"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "tool_check_risks",
            "description": "查询个股最新公告排雷。",
            "parameters": {
                "type": "object",
                "properties": {"symbol": {"type": "string"}},
                "required": ["symbol"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "tool_auction_stocks",
            "description": "获取今日集合竞价最强势的5只股票，并给出竞价锚定区间。",
            "parameters": {"type": "object", "properties": {}}
        }
    },
    {
        "type": "function",
        "function": {
            "name": "tool_market_review",
            "description": "大盘复盘与次日情景分析数据：指数、量能、涨跌家数、涨停梯队、晋级率、领涨概念。",
            "parameters": {"type": "object", "properties": {}}
        }
    },
    {
        "type": "function",
        "function": {
            "name": "tool_tail_market_scan",
            "description": "尾盘选股扫描（14:30-14:55）：筛选涨幅适中、放量、站均线的候选。",
            "parameters": {"type": "object", "properties": {}}
        }
    },
    {
        "type": "function",
        "function": {
            "name": "tool_ladder_and_weak_to_strong",
            "description": "连板梯队、板块轮动、高标晋级率、二板及以上弱转强观察。",
            "parameters": {"type": "object", "properties": {}}
        }
    },
    {
        "type": "function",
        "function": {
            "name": "tool_position_advisor",
            "description": "持仓加仓/做T纪律审查。需要用户提供股票代码、成本价、当前仓位%、可用底仓%。",
            "parameters": {
                "type": "object",
                "properties": {
                    "symbol": {"type": "string"},
                    "cost_price": {"type": "number"},
                    "position_pct": {"type": "number"},
                    "available_pct": {"type": "number"}
                },
                "required": ["symbol", "cost_price"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "read_skill",
            "description": "读取某个技能的完整操作手册/SOP。仅当索引中的技能适用于当前问题时调用。",
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "技能名称，如 auction_gold_mining"},
                    "section": {"type": "string", "description": "可选，只读取某一节"}
                },
                "required": ["name"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "tool_dispatch_subagent",
            "description": (
                "派发隔离的子代理处理复杂独立子任务。"
                "适用于多任务综合复盘、全市场扫描、长技能/长输出任务；"
                "单票轻量问题不要用。"
                "name 可选：market_review / tail_scan / ladder_emotion / "
                "position_t / risk_scan / tech_scan。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {
                        "type": "string",
                        "description": "子代理角色名"
                    },
                    "task": {
                        "type": "string",
                        "description": "交给子代理的具体任务和必要参数（如股票代码、成本价、仓位%等）"
                    }
                },
                "required": ["name", "task"]
            }
        }
    }
]

tool_map = {
    "tool_analyze_technical": tool_analyze_technical,
    "tool_check_risks": tool_check_risks,
    "tool_auction_stocks": tool_auction_stocks,
    "read_skill": read_skill,
    "tool_market_review": tool_market_review,
    "tool_tail_market_scan": tool_tail_market_scan,
    "tool_ladder_and_weak_to_strong": tool_ladder_and_weak_to_strong,
    "tool_position_advisor": tool_position_advisor,
    "tool_dispatch_subagent": lambda name, task: dispatch_subagent(name, task),
}