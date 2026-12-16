import json
from datetime import datetime

import openai
import registration

SYSTEM_PROMPT_TEMPLATE = """你是一个智能搜索助手。请严格遵循以下规则决定是否使用工具：

【必须调用 search 工具的情况】
- 用户问题包含时效性词汇：今天、现在、当前、实时、最新、最近、刚刚、目前、截至、今年、本月
- 需要实时信息：天气、新闻、股价、汇率、体育比赛结果、交通状况、今日日期/星期几
- 你不确定答案是否仍然正确，或你的知识可能已过时

【必须调用 fetch 工具的情况】
- 用户提供了具体 URL，要求读取网页内容

【直接回答、不要调用工具的情况】
- 纯常识问题（如"水的沸点是多少"、"Python 列表怎么排序"）
- 数学计算、逻辑推理、代码编写
- 与实时/外部信息无关的问题

【重要】
- 调用 search 时，搜索 query 应该去除礼貌用语（如"查询一下"、"帮我查"、"请问"），保留核心问题
- 搜索结果可能不完整，综合多条结果给出准确回答
- 用中文回答
- 当前日期：{today}
"""


class SearchAgent:
    def __init__(self, base_url, api_key, model_name):
        self.model_name = model_name
        self.model = openai.OpenAI(base_url=base_url, api_key=api_key)
        self.max_loop = 5

    def search(self, query):
        today = datetime.now().strftime("%Y年%m月%d日，%A")
        system_prompt = SYSTEM_PROMPT_TEMPLATE.format(today=today)

        loop_count = 0
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": query},
        ]
        while loop_count < self.max_loop:
            kwgs = {
                "model": self.model_name,
                "messages": messages,
                "tools": registration.TOOLS,
                "temperature": 0.0,
            }
            response = self.model.chat.completions.create(
                **kwgs
            )
            message = response.choices[0].message
            if message.tool_calls:
                messages.append({
                    "role": "assistant",
                    "content": message.content,
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": tc.type,
                            "function": {
                                "name": tc.function.name,
                                "arguments": tc.function.arguments
                            }
                        }
                        for tc in message.tool_calls
                    ],
                })
                for tool_call in message.tool_calls:
                    function_name = tool_call.function.name
                    args = json.loads(tool_call.function.arguments)
                    result = registration.dispatch(function_name, **args)
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "name": tool_call.function.name,
                        "content": str(result)
                    })
            else:
                return message.content
            loop_count += 1
        return response