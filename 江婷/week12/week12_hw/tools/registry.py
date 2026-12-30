"""
工具注册表：一处定义 schema，三处（Function Call / CLI / MCP）共用。

第 12 周作业（在 harness 中派发 subagent）在「搜索 → 溯源」两工具之上，
加第三个工具 dispatch_subagent：
  web_search         → 联网检索（找网页、拿链接与摘要）
  extract_url        → 读原文（按链接抓正文，核对来源）
  dispatch_subagent  → 把可独立完成的子任务交给子代理，只回收最后结论

权限边界（课件 P20）：
  CHILD_TOOLS 是子代理能用的白名单，是父工具集的真子集，不含 dispatch_subagent；
  因此子代理天然无法再派子代理，深度锁死为 1 层、权限只减不增。

工具描述是写给模型看的，不是写给老师看的：模型完全靠它决定调哪个工具。
"""

from . import web_search
from . import mock_store
from . import subagent

# ---------------------------------------------------------------- 工具实现
# 实现与 schema 分开放：TOOL_IMPLS 管「怎么执行」，TOOL_SPECS 管「模型看到什么」。
TOOL_IMPLS = {
    "web_search": web_search.web_search,
    "extract_url": web_search.extract_url,
    "dispatch_subagent": subagent.dispatch_subagent,
}

# 子代理白名单：父工具集去掉派发工具。权限只减不增。
CHILD_TOOLS = {"web_search", "extract_url"}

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
    {
        "type": "function",
        "function": {
            "name": "dispatch_subagent",
            "description": (
                "把一个能独立完成的子任务派发给子代理，子代理在独立上下文里跑一个小循环，"
                "最后只回一段结论与来源。当问题包含两个及以上相互独立的检索/核查目标"
                "（如「对比 A 与 B」「分别查 X 和 Y 并给来源」）时，应优先用本工具为每路各派一个子代理，"
                "再汇总结论，不要在主对话里串行搜完所有分枝。"
                "\n不要用于："
                "① 只查一个网页或核对一个已知链接 → 直接用 web_search / extract_url，省一次子代理开销；"
                "② 涉及个体化诊疗/用药的问题 → 直接说明边界，连查都不要派；"
                "③ 你本身就是子代理 → 你没有这个工具，也不能再往下派。"
                "\n注意：子代理看不到主对话历史，task 必须把背景、范围和输出要求写完整；"
                "它只拿 web_search / extract_url 两个工具，最多跑 3 步，只回最后结论。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "task": {
                        "type": "string",
                        "description": "完整的子任务说明（自带背景与范围，不依赖主对话）。"
                                       "例：「检索 2025 年专病库建设规范的公开要点，给出 3 条带链接的结论，查不到就如实说明」。",
                    },
                    "role": {
                        "type": "string",
                        "description": "子代理角色名，默认「资料核查员」。只影响子代理提示词，不放大权限。",
                    },
                    "max_steps": {
                        "type": "integer",
                        "description": "子代理最多调用几次工具，默认 3，上限 5。够用即可，别把预算给满。",
                    },
                },
                "required": ["task"],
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


def child_specs() -> list[dict]:
    """子代理看到的工具清单：父工具集里去掉派发工具（权限只减不增）。"""
    return [s for s in TOOL_SPECS if s["function"]["name"] in CHILD_TOOLS]


def dispatch_child(name: str, args: dict) -> dict:
    """子代理的工具执行入口：白名单之外一律拒绝，不进入 impl。"""
    if name not in CHILD_TOOLS:
        return {"ok": False, "content": f"子代理无权调用 {name}；可用工具：{', '.join(sorted(CHILD_TOOLS))}",
                "error_type": "exec_error", "latency_ms": 0, "data": None}
    return dispatch(name, args)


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

    # 派发工具的 depth 只能由 harness 决定，不接受模型参数覆盖
    if name == "dispatch_subagent":
        call_args = dict(args)
        call_args["depth"] = 0
        return impl(**call_args)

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
