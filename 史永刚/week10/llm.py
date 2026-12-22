"""离线 mock 模型：按问题类型规划工具调用，并把观察拼成回答。"""

import json
import re
from dataclasses import dataclass, field


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: str


@dataclass
class ChatResult:
    content: str = ""
    tool_calls: list = field(default_factory=list)


CONCEPT_CUES = ("什么是", "是什么", "解释", "概念", "笔记", "介绍一下", "介绍")
LOCAL_TOPICS = ("rag", "分块", "bm25", "向量检索", "混合检索", "rrf",
                "crossencoder", "图谱", "检索评测", "agent", "来源", "引用")
GREETINGS = {"你好", "嗨", "hello", "hi", "在吗", "在不在"}


class MockBackend:
    name = "mock"

    def __init__(self):
        self.reset()

    def reset(self):
        self.started = False
        self.plan = []
        self.obs = []
        self.last_tool = None
        self.need_fetch = False
        self.fetched = False
        self.question = ""

    def chat(self, messages, tools=None):
        user = next(m["content"] for m in reversed(messages) if m["role"] == "user")
        tool_msgs = [m for m in messages if m["role"] == "tool"]
        if not self.started:
            self.started = True
            self.question = user
            self.plan, self.need_fetch = self._plan(user)
        if len(tool_msgs) > len(self.obs):
            self.obs.append((self.last_tool, tool_msgs[-1]["content"]))

        if self.plan:
            name, args = self.plan.pop(0)
            self.last_tool = name
            return ChatResult("", [ToolCall(self._next_id(), name,
                                            json.dumps(args, ensure_ascii=False))])

        if self.need_fetch and not self.fetched and self.obs:
            self.fetched = True
            search_obs = next((c for n, c in self.obs if n == "web_search"), "")
            urls = re.findall(r"https?://[^\s]+", search_obs)
            if urls:
                self.last_tool = "fetch_page"
                return ChatResult("", [ToolCall(self._next_id(), "fetch_page",
                                                json.dumps({"url": urls[0].rstrip("，。"),
                                                            "max_chars": 1500}))])

        return ChatResult(self._answer(), [])

    def _next_id(self):
        return f"mock_{len(self.obs) + 1}"

    def _plan(self, q):
        ql = q.lower().strip()
        if ql in GREETINGS or len(ql) < 4:
            return [], False
        if "算" in q or re.search(r"\d\s*[-+*/%]\s*\d", q):
            expr = re.sub(r"[^0-9\.\+\-\*/%\(\)\s]", "", q).strip()
            if expr:
                return [("calculator", {"expression": expr})], False
        if any(k in q for k in ("几点", "时间", "日期", "今天", "星期")):
            return [("get_datetime", {})], False
        if any(c in q for c in CONCEPT_CUES) and any(t in ql for t in LOCAL_TOPICS):
            return [("search_notes", {"query": q})], False

        need_fetch = any(k in q for k in ("详细", "详情", "总结", "摘录",
                                          "原文", "内容", "介绍"))
        return [("web_search", {"query": self._query(q), "count": 5})], need_fetch

    def _query(self, q):
        q = q.strip()
        q = re.sub(r"^(请|麻烦|你)?(帮我)?(上网查一下|查一下|搜索一下|搜索|搜一下|"
                   r"查查|查一查|看看|告诉我)", "", q)
        q = q.replace("最近", "最新").replace("有什么", "").replace("是什么", "").replace("吗", "")
        q = re.sub(r"[？?。！!，,]", " ", q)
        return " ".join(q.split()) or q

    def _answer(self):
        if not self.obs:
            return ("（离线 mock）我可以联网搜索、抓取网页、计算、查时间、"
                    "检索课程笔记。")
        parts = []
        for name, content in self.obs:
            if name == "web_search":
                parts.append("联网搜索结果：\n" + content)
            elif name == "fetch_page":
                parts.append("网页摘录：\n" + content[:800])
            else:
                parts.append(content)
        return "\n\n".join(parts)
