"""
工具注册表：一处定义 schema，循环与 Provider 都只认它。

两个工具：
  web_search  关键词搜索网页（Bing RSS）—— 找近期活动/福利的主力
  fetch_page  打开某个链接看正文 —— 核实摘要细节用

description 就是给模型看的提示词（课程第 9 讲）：
写清「能干什么」+「什么时候该用」，模型选错工具大多是因为描述含糊。
"""

from . import web_search as ws

TOOL_IMPLS = {
    "web_search": ws.web_search,
    "fetch_page": ws.fetch_page,
}

TOOL_SPECS = [
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": (
                "搜索网页，返回标题、链接、日期和摘要。用于查找近期的新闻、活动、"
                "优惠、免费额度、价格等需要最新信息的问题。问「最近」「现在」"
                "「有没有免费额度」时必须用这个；不要凭记忆回答。"
                "关键词用中文效果最好，可以多搜几个不同角度。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "搜索关键词，例如：AI 免费API 额度 2026年12月",
                    },
                    "limit": {
                        "type": "integer",
                        "description": "返回条数，默认 5，最多 10",
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fetch_page",
            "description": (
                "抓取一个网页的标题和正文片段。用于打开 web_search 返回的链接，"
                "核实摘要里的细节（额度数字、截止时间、领取方式）。"
                "不要用它访问本机文件，只接受 http/https 链接。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {
                        "type": "string",
                        "description": "要抓取的 http/https 链接",
                    },
                    "max_chars": {
                        "type": "integer",
                        "description": "正文最多返回多少字，默认 1200",
                    },
                },
                "required": ["url"],
            },
        },
    },
]

TOOL_NAMES = [s["function"]["name"] for s in TOOL_SPECS]


def get_specs(names: list[str] | None = None) -> list[dict]:
    if not names:
        return TOOL_SPECS
    wanted = set(names)
    return [s for s in TOOL_SPECS if s["function"]["name"] in wanted]


def dispatch(name: str, args: dict) -> dict:
    """
    执行一个工具。永远不抛异常——失败也要变成结构化结果，
    否则一次接口报错就把整条 Agent 循环打断。
    """
    impl = TOOL_IMPLS.get(name)
    if impl is None:
        return {
            "ok": False,
            "content": f"【工具错误】没有名为 {name} 的工具。可用工具：{', '.join(TOOL_NAMES)}。\n"
                       "下一步：改用可用工具重新调用。",
            "error_type": "exec_error",
            "latency_ms": 0,
            "data": None,
        }
    try:
        return impl(**args)
    except TypeError as e:
        return {
            "ok": False,
            "content": f"【参数错误】{name} 的参数不匹配：{e}\n"
                       f"下一步：对照工具说明修正参数后重新调用。",
            "error_type": "exec_error",
            "latency_ms": 0,
            "data": None,
        }
    except Exception as e:  # 兜底，保证循环不断
        return {
            "ok": False,
            "content": f"【工具异常】{name} 执行出错：{type(e).__name__}: {e}\n"
                       f"下一步：如实说明工具失败，不要编造结果。",
            "error_type": "exec_error",
            "latency_ms": 0,
            "data": None,
        }
