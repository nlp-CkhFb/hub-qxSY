"""
Function Call 模式：把工具 schema 直接交给模型，由模型返回结构化的 tool_calls。

这是三种方式里最短路径：模型 → 进程内函数，没有子进程、没有协议层。
优点是快且参数结构化；缺点是「工具清单」必须写进每次请求，工具一多就吃上下文。
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from harness.react import Emit, run_agent  # noqa: E402
from tools import registry  # noqa: E402


class FunctionCallProvider:
    name = "function_call"

    def openai_tools(self) -> list[dict]:
        # 必须返回完整的 OpenAI function-calling schema（{type, function:{...}}），
        # 不能返回前端用的精简视图 get_specs()——那缺 function 外层，服务端会报
        # "body.tools.0.function: Field required"。
        # 三个工具都暴露：web_search / extract_url / dispatch_subagent。
        # 子代理的可见范围由 harness.react.run_agent 按 depth 和 registry.child_specs() 收窄。
        return registry.get_python_schema()

    async def call(self, tool_name: str, args: dict) -> dict:
        return registry.dispatch(tool_name, args)


async def run(question: str, emit: Emit | None = None, max_steps: int = 8,
              history=None, context=None, memory_block: str = "", skills_index: str = ""):
    """
    跑一次 Function Call Agent。

    注意：保留 history/context/... 这几个可选参数是为了兼容上层（网页服务）的旧调用签名，
    但本讲的 run_agent 循环并不消费它们——硬塞进去会直接 TypeError（签名对不上）。
    如需记忆/压缩，应在 run_agent 内部支持后再透传，这里只传循环真正接受的参数。
    """
    return await run_agent(question, FunctionCallProvider(), max_steps=max_steps, emit=emit)
