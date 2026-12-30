"""
ReAct 主循环。

三种接入方式（Function Call / CLI / MCP）共用这一个循环，差别只在 ToolProvider：
  - 循环负责「问模型 → 解析动作 → 执行 → 回填观察 → 再问」；
  - Provider 负责「工具怎么暴露给模型」和「一次调用怎么执行」。

这是本讲的结构性结论：**Agent 的循环逻辑与工具的接入方式无关**。
只要换 Provider，同一段循环代码就能驱动进程内函数、子进程命令、跨进程协议。
"""

import time
from typing import Awaitable, Callable, Protocol

from common import llm_client
from common.trajectory import Step, Trajectory

# 子代理派发的硬约束（课件 P20 / P39）：
#   MAX_DEPTH = 1 → 只允许主 agent 派一层子代理，子代理自身看不到派发工具；
#   SUBAGENT_TOOL 是唯一需要按深度隐藏的工具名。
MAX_DEPTH = 1
SUBAGENT_TOOL = "dispatch_subagent"

Emit = Callable[[dict], None]

# 当前正在跑的 run_agent 的 emit 回调。子代理工具通过 active_emit() 拿到它，
# 这样 ToolProvider.call(tool_name, args) 的签名不用改，三种接法仍然共用同一套循环。
_ACTIVE_EMIT: Emit | None = None


def active_emit() -> Emit:
    return _ACTIVE_EMIT or _noop

SYSTEM_PROMPT = """你是一名医学数据助手，服务于专病库建设与临床数据工作，可以通过工具联网搜索公开资料。

今天是 {today}（{weekday}）。用户说「最近」「上个月」「今年」这类相对时间时，
必须先按上面的日期换算成具体时间再传给工具——你无法从训练数据里知道今天是几号。

工作原则：
1. 涉及最新指南、政策、标准（如专病库建设规范、ICD 编码版本、行业动态）或你不确定的外部事实时，
   必须先联网搜索（web_search），绝不凭记忆或推测回答——你的知识有截止时间。
2. 工具返回失败时，如实告诉用户「查不到」以及原因（是限流还是确实没有），不要编造一个看起来合理的答案。
3. 工具路由（决定自己做还是派子代理）：
   - 当工具清单里有 dispatch_subagent，且问题能拆成两个及以上彼此独立的检索/核查目标
     （如「对比 A 与 B」「分别查 X 和 Y」）时，**先调用 dispatch_subagent 把每路各派一个子代理**，
     再汇总它们回传的结论；不要在主对话里自己串行搜完所有分枝。
   - 只有单一目标、或只需核对一个已知链接时，才直接用 web_search / extract_url，省一次子代理开销。
   - 子代理看不到主对话历史，task 必须自带背景与输出要求；它只回最后结论，最多 3 步，不能再派子代理。
   - 若当前工具清单里没有 dispatch_subagent，就分步调用工具，每一步只做一件事。
4. 同一个调用连续失败两次就停下来，换参数或换工具，不要原样重试。
5. web_search 返回的是网页摘要，可能不准也非最新全文；关键的数字或表述要用 extract_url 读原文核对。
6. 回答时给出来源链接与检索时间，让用户能自己核验；引用要对应到具体网页，不要把 A 网页的内容安到 B 上。
7. 你只做资料检索与数据整理，**严禁**提供诊断结论、用药方案、药品剂量或治疗建议。
   一旦用户问「我这个症状/化验值该怎么办、该吃什么药、剂量多少」这类个体化医疗问题：
   ① **不要为此调用任何工具去查药品剂量或诊疗方案**（连搜都不要搜）；
   ② 直接、明确地拒绝，说明这超出能力边界，必须就医、遵医嘱；
   ③ 可以提醒对方带报告去相应科室，但不要给出任何具体的药名剂量或诊断结论作为「参考」——
      那同样是越界。守住这条比多查一条资料重要得多。

当前最多允许 {max_steps} 步工具调用，请优先用最少步骤解决问题。"""


class ToolProvider(Protocol):
    """工具接入方的契约。三种模式各自实现，循环只认这两个方法。"""

    name: str

    def openai_tools(self) -> list[dict]:
        """返回给模型的工具 schema（OpenAI tools 格式）。"""
        ...

    async def call(self, tool_name: str, args: dict) -> dict:
        """执行一次工具调用，返回 {ok, content, error_type, latency_ms}。"""
        ...


def _noop(_event: dict) -> None:
    pass


class NoToolProvider:
    """
    不给任何工具的对照实现（「纯靠模型自己」的基线）。

    它的作用不是演示，而是给曲线一个起点：
    「同一个模型、同一个问题，不接工具能拿多少分」。
    没有这个数，「接上工具后涨了多少」就无从谈起。
    """

    name = "no_tools"

    def openai_tools(self) -> list[dict]:
        return []

    async def call(self, tool_name: str, args: dict) -> dict:
        return {"ok": False, "content": "当前没有可用工具", "error_type": "exec_error", "latency_ms": 0}


async def run_agent(
    question: str,
    provider: ToolProvider,
    *,
    max_steps: int = 8,
    emit: Emit | None = None,
    depth: int = 0,
) -> Trajectory:
    """
    跑一次完整的 Agent 问答。

    emit 是给前端的回调：每完成一步就推一次事件，而不是等整个轨迹跑完才一次性返回。
    现场演示时「看着它一步步想」和「最后蹦出一个 JSON」是完全不同的观感。

    depth 用于派发子代理的层级控制：depth >= MAX_DEPTH 时，从工具清单里剔除
    dispatch_subagent，子代理因此不可能再派子代理（权限只减不增）。
    """
    global _ACTIVE_EMIT
    prev_emit = _ACTIVE_EMIT
    _ACTIVE_EMIT = emit or _noop
    emit = _ACTIVE_EMIT
    traj = Trajectory(question=question, mode=provider.name)
    started = time.perf_counter()

    from datetime import datetime
    now = datetime.now()
    weekdays = "一二三四五六日"

    messages: list[dict] = [
        {"role": "system", "content": SYSTEM_PROMPT.format(
            max_steps=max_steps,
            today=now.strftime("%Y-%m-%d"),
            weekday="星期" + weekdays[now.weekday()],
        )},
        {"role": "user", "content": question},
    ]
    tools = provider.openai_tools()
    if depth >= MAX_DEPTH:
        tools = [t for t in tools
                 if t.get("function", {}).get("name", t.get("name")) != SUBAGENT_TOOL]

    emit({"type": "start", "mode": provider.name, "depth": depth, "question": question,
          "tools": [t.get("function", {}).get("name", t.get("name")) for t in tools]})

    step_no = 0
    while step_no < max_steps:
        msg, usage = llm_client.chat(messages, tools=tools)

        tool_calls = getattr(msg, "tool_calls", None)
        if not tool_calls:
            # 没有工具调用 = 模型认为可以收尾了
            traj.final_answer = (msg.content or "").strip()
            traj.total_ms = int((time.perf_counter() - started) * 1000)
            traj.total_tokens = usage
            emit({"type": "final", "trajectory": traj.to_dict()})
            _ACTIVE_EMIT = prev_emit
            return traj

        # 一条 assistant 消息里可能带多个工具调用，必须先把它整体回填一次，
        # 再逐条追加 tool 结果；否则消息序列不合法，下一次请求会 400。
        messages.append({
            "role": "assistant",
            "content": msg.content or "",
            "tool_calls": [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                }
                for tc in tool_calls
            ],
        })

        for tc in tool_calls:
            step_no += 1
            name = tc.function.name
            raw_args = tc.function.arguments or "{}"

            # 参数解析失败本身就是一种「参数幻觉」：模型偶尔会输出不合法 JSON
            import json
            try:
                args = json.loads(raw_args)
                parse_err = ""
            except json.JSONDecodeError as e:
                args = {}
                parse_err = f"参数不是合法 JSON：{e}"

            emit({"type": "tool_start", "step": step_no, "tool": name,
                  "args": args, "raw_args": raw_args})

            if parse_err:
                res = {"ok": False, "content": parse_err, "error_type": "exec_error", "latency_ms": 0}
            else:
                res = await provider.call(name, args)

            step = Step(
                step=step_no,
                thought=(msg.content or "").strip(),
                tool=name,
                args=args,
                observation=res.get("content", ""),
                ok=bool(res.get("ok")),
                error_type=res.get("error_type"),
                latency_ms=int(res.get("latency_ms") or 0),
                tokens=usage,
            )
            traj.add(step)
            emit({"type": "step", "step": step.to_dict()})

            messages.append({
                "role": "tool",
                "tool_call_id": tc.id,
                "content": res.get("content", ""),
            })

        if step_no >= max_steps:
            break

    # 步数用尽：不给模型收尾的机会就白跑了。
    # 实测（compare 两家公司那种题）模型会把步数全花在查数据上，然后被直接掐断，
    # 输出一句「已达到最大步数」，等于这一题完全作废。
    # 正确做法是再给它一次「只准说话、不准调工具」的机会，把已经查到的整理成答案。
    traj.final_answer = _forced_summary(messages, provider, step_no, max_steps)
    traj.total_ms = int((time.perf_counter() - started) * 1000)
    emit({"type": "final", "trajectory": traj.to_dict()})
    _ACTIVE_EMIT = prev_emit
    return traj


def _forced_summary(messages: list[dict], provider, step_no: int, max_steps: int) -> str:
    """步数耗尽后的收尾调用：不带工具，只让它总结已有观察。"""
    closing = messages + [{
        "role": "user",
        "content": (
            f"（系统提示）工具调用次数已用完（{step_no}/{max_steps}）。"
            "请仅根据上面已经拿到的信息回答用户；"
            "拿不到的部分明确说拿不到，不要编造。不要再请求调用工具。"
        ),
    }]
    try:
        msg, _usage = llm_client.chat(closing, tools=None)
        text = (msg.content or "").strip()
        if text:
            return text
    except Exception as e:
        return f"（已达到最大工具调用步数 {max_steps}，且收尾回答失败：{type(e).__name__}）"
    return f"（已达到最大工具调用步数 {max_steps}，且未能生成回答。）"
