"""
工具注册表：一处定义 schema，三处（Function Call / CLI / MCP）共用。

第 10 周作业（联网搜索 Agent）只暴露两个工具，共享同一个 Tavily 后端：
  web_search  → 联网检索（找网页、拿链接与摘要）
  extract_url → 读原文（按链接抓正文，核对来源）

为什么是这两个、而不是把课上全部知识层工具都留下：
  - 作业考点是「联网搜索能力」，两个工具构成「搜索 → 溯源」最小闭环；
  - 工具数是路由精度的直接成本，工具越少模型越不会选错；
  - 每个 description 都点名「什么时候别用我、去用另一个」——这句边界声明
    是给模型看的路由信号，比能力描述更值钱。

工具描述是写给模型看的，不是写给老师看的：模型完全靠它决定调哪个工具。
"""

from . import web_search
from . import mock_store

# ---------------------------------------------------------------- 工具实现
# 实现与 schema 分开放：TOOL_IMPLS 管「怎么执行」，TOOL_SPECS 管「模型看到什么」。
TOOL_IMPLS = {
    "web_search": web_search.web_search,
    "extract_url": web_search.extract_url,
}

# ---------------------------------------------------------------- Schema 定义
TOOL_SPECS = [
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": (
                "联网搜索公开网页，返回标题 + 链接 + 摘要片段，用于回答需要**最新信息或外部资料**的问题："
                "最新政策/指南、行业动态、某概念的公开解释、某个事实的出处。"
                "模型知识有截止时间，涉及「最近/今年/最新」或你不确定的事实，必须用它，不要凭记忆答。"
                "\n不要用于："
                "① 已经拿到具体链接、要读全文核对细节 → 用 extract_url；"
                "② 需要给出医疗/诊疗建议的问题——那超出本助手能力，直接说明边界。"
                "\n返回是网页摘要，可能不准；回答要引用具体链接，必要时再用 extract_url 读原文核实。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "搜索关键词。用短而通用的词或短语，不要用整句话（命中率低）。"
                                       "例：「专病库 建设规范」而不是「请问专病库应该怎么建设才符合标准」。",
                    },
                    "max_results": {
                        "type": "integer",
                        "description": "返回条数，默认 5，最多 10。够用即可，越多上下文越长。",
                    },
                    "search_depth": {
                        "type": "string",
                        "enum": ["basic", "advanced"],
                        "description": "搜索深度。默认 basic（省额度）；需要更全的召回再用 advanced（扣双倍额度）。",
                    },
                    "topic": {
                        "type": "string",
                        "enum": ["general", "news"],
                        "description": "检索范围。默认 general；问最近的新闻/政策用 news，可配合 days 限定天数。",
                    },
                    "days": {
                        "type": "integer",
                        "description": "topic=news 时限定最近 N 天（1-365）。可选。",
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "extract_url",
            "description": (
                "按给定的网页链接读取正文原文，用于**核对 web_search 摘要里没写全的细节**，"
                "或确认某个数字/表述到底是不是网页里写的。"
                "\n不要用于：还没有链接、只是想找资料 → 先用 web_search 拿到链接再决定读哪条。"
                "\n返回的是正文片段（有长度上限），引用时注明来源链接，注意时效性。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "urls": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "要读取的链接列表，来自 web_search 的结果。最多 5 条。",
                    },
                    "max_chars": {
                        "type": "integer",
                        "description": "每条正文保留的字符数，默认 1200，上限 4000。够用即可，别一次拉太长。",
                    },
                },
                "required": ["urls"],
            },
        },
    },
]


def get_specs() -> list[dict]:
    """给 Python 侧用的精简视图（CLI / MCP 包装与前端展示都用它）。"""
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


def get_python_schema() -> list[dict]:
    """原样返回 OpenAI function-calling 的 schema。"""
    return TOOL_SPECS


def dispatch(name: str, args: dict) -> dict:
    """
    执行一个工具。永远不抛异常——失败也要变成结构化结果，
    否则一次接口报错就把整条 Agent 循环打断，学生看不到「失败后怎么恢复」。

    mock 模式（TOOLS_MOCK=1）：先查离线样例（命中就回放，不联网）；
    失败注入（TOOLS_FORCE_ERROR）也在此时生效，用于确定性地考「工具失败后模型怎么反应」。
    """
    impl = TOOL_IMPLS.get(name)
    if impl is None:
        return {"ok": False, "content": f"没有名为 {name} 的工具",
                "error_type": "exec_error", "latency_ms": 0, "data": None}

    if mock_store.enabled():
        forced = mock_store.forced_result(name, args)
        if forced is not None:
            return forced
        hit = mock_store.lookup(name, args)
        if hit is not None:
            return hit

    try:
        return impl(**args)
    except TypeError as e:
        return {"ok": False, "content": f"参数不匹配：{e}",
                "error_type": "exec_error", "latency_ms": 0, "data": None}
    except Exception as e:  # 兜底，保证循环不断
        return {"ok": False, "content": f"工具执行异常：{type(e).__name__}: {e}",
                "error_type": "exec_error", "latency_ms": 0, "data": None}
