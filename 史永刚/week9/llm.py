"""LLM 后端：OpenAI 兼容接口 + 离线 mock。"""

import json
import os
import re
from dataclasses import dataclass, field

import requests


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: str


@dataclass
class ChatResult:
    content: str = ""
    tool_calls: list = field(default_factory=list)
    usage: dict = field(default_factory=dict)


def has_key():
    return bool(os.getenv("LLM_API_KEY") or os.getenv("DEEPSEEK_API_KEY"))


class OpenAIBackend:
    """任意 OpenAI 兼容服务：DeepSeek、vLLM、网关。"""

    name = "openai"

    def __init__(self):
        self.key = os.getenv("LLM_API_KEY") or os.getenv("DEEPSEEK_API_KEY")
        if not self.key:
            raise RuntimeError("未配置 LLM_API_KEY（或 DEEPSEEK_API_KEY）")
        self.base = os.getenv("LLM_BASE_URL", "https://api.deepseek.com").rstrip("/")
        self.model = os.getenv("LLM_MODEL", "deepseek-chat")

    def chat(self, messages, tools=None):
        payload = {"model": self.model, "messages": messages, "temperature": 0}
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        r = requests.post(f"{self.base}/chat/completions",
                          headers={"Authorization": f"Bearer {self.key}"},
                          json=payload, timeout=120)
        if r.status_code >= 400:
            raise RuntimeError(f"API {r.status_code}: {r.text[:300]}")
        data = r.json()
        msg = data["choices"][0]["message"]
        calls = [ToolCall(c["id"], c["function"]["name"], c["function"]["arguments"])
                 for c in msg.get("tool_calls") or []]
        return ChatResult(msg.get("content") or "", calls, data.get("usage") or {})


class MockBackend:
    """离线模型：按问题类型规划工具调用，再把观察拼成回答。"""

    name = "mock"

    def __init__(self):
        self.reset()

    def reset(self):
        self.started = False
        self.plan = []
        self.idx = 0
        self.obs = []

    def chat(self, messages, tools=None):
        user = next(m["content"] for m in reversed(messages) if m["role"] == "user")
        tool_msgs = [m for m in messages if m["role"] == "tool"]
        if not self.started:
            self.started = True
            self.plan = self._plan(user)
        if len(tool_msgs) > len(self.obs):
            self.obs.append(tool_msgs[-1]["content"])
        if self.idx < len(self.plan):
            name, args = self.plan[self.idx]
            self.idx += 1
            return ChatResult("", [ToolCall(f"mock_{self.idx}", name,
                                            json.dumps(args, ensure_ascii=False))])
        return ChatResult(self._answer(), [])

    def _plan(self, q):
        plan = []
        if any(k in q for k in ("什么是", "解释", "查一下", "搜索", "概念", "笔记", "是什么")):
            plan.append(("search_notes", {"query": q}))
        if "算" in q or re.search(r"\d\s*[-+*/%]\s*\d", q):
            expr = re.sub(r"[^0-9\.\+\-\*/%\(\)\s]", "", q).strip()
            if expr:
                plan.append(("calculator", {"expression": expr}))
        if any(k in q for k in ("几点", "时间", "日期", "今天", "星期")):
            plan.append(("get_datetime", {}))
        if any(k in q for k in ("待办", "记一下", "提醒", "任务")):
            if any(k in q for k in ("列出", "看看", "有哪些", "list")):
                plan.append(("todo", {"action": "list"}))
            else:
                item = re.sub(r"^(记一下|提醒我|待办)[:：]?", "", q).strip(" ：:，,")
                plan.append(("todo", {"action": "add", "item": item or q}))
        m = re.search(r"[\w\-]+\.txt", q)
        if m and any(k in q for k in ("读", "打开", "看")):
            plan.append(("read_text_file", {"path": m.group(0)}))
        return plan

    def _answer(self):
        if not self.obs:
            return ("（离线 mock）我可以帮你：计算、查时间、检索笔记、管理待办、"
                    "读 workspace 里的文件。")
        if len(self.obs) == 1:
            return f"结果：{self.obs[0]}"
        return "结果：\n" + "\n".join(f"{i}. {o}" for i, o in enumerate(self.obs, 1))


def make_backend(name="auto"):
    if name == "mock":
        return MockBackend()
    if name == "openai":
        return OpenAIBackend()
    return OpenAIBackend() if has_key() else MockBackend()
