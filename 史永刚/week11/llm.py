"""离线 mock 模型：按问题类型规划工具调用；命中技能时按技能步骤执行。"""

import json
import re
from dataclasses import dataclass, field
from urllib.parse import urlparse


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
        self.skill = None
        self._id = 0
        self.topic = ""
        self.r_queries = []
        self.r_stage = 0
        self.r_obs = []
        self.r_urls = None
        self.r_pending_url = ""
        self.r_fetches = []
        self.r_ref = False

    def _next_id(self):
        self._id += 1
        return f"mock_{self._id}"

    def _call(self, name, args):
        self.last_tool = name
        return ChatResult("", [ToolCall(self._next_id(), name,
                                        json.dumps(args, ensure_ascii=False))])

    def chat(self, messages, tools=None):
        user = next(m["content"] for m in reversed(messages) if m["role"] == "user")
        tool_msgs = [m for m in messages if m["role"] == "tool"]

        if not self.started:
            self.started = True
            self.question = user
            system = "\n".join(m.get("content", "") for m in messages if m["role"] == "system")
            self.skill = "research_brief" if "【技能正文：research_brief】" in system else None
            if self.skill == "research_brief":
                self._init_research(user)
            else:
                self.plan, self.need_fetch = self._plan(user)

        if self.skill == "research_brief":
            return self._chat_research(tool_msgs)

        if len(tool_msgs) > len(self.obs):
            self.obs.append((self.last_tool, tool_msgs[-1]["content"]))
        if self.plan:
            name, args = self.plan.pop(0)
            return self._call(name, args)
        if self.need_fetch and not self.fetched and self.obs:
            self.fetched = True
            search_obs = next((c for n, c in self.obs if n == "web_search"), "")
            urls = re.findall(r"https?://[^\s]+", search_obs)
            if urls:
                return self._call("fetch_page", {"url": urls[0].rstrip("，。"),
                                                 "max_chars": 1500})
        return ChatResult(self._answer(), [])

    # ── research_brief 技能路径 ─────────────────────────────────────────

    def _init_research(self, user):
        self.topic = self._topic(user)
        suffix = "报告" if "报告" not in self.topic else "最新进展"
        self.r_queries = [self.topic, f"{self.topic} {suffix}"]
        self.r_stage = 0
        self.r_obs = []
        self.r_urls = None
        self.r_fetches = []
        self.r_ref = False

    def _topic(self, q):
        q = q.strip()
        q = re.sub(r"^(请|麻烦|你)?(帮我)?(调研一下|调研|研究一下|研究|查一下|查找|"
                   r"整理一下|写一份|做个|做一份|写个)", "", q)
        q = re.sub(r"(，|,)?\s*(写一份|做个|做一份|写个)?\s*(调研简报|调研报告|简报|报告|综述)\s*$",
                   "", q)
        q = q.replace("关于", " ")
        q = re.sub(r"[？?。！!]", " ", q)
        return " ".join(q.split()) or q

    def _chat_research(self, tool_msgs):
        if len(tool_msgs) > len(self.r_obs):
            name, content = self.last_tool, tool_msgs[-1]["content"]
            self.r_obs.append((name, content))
            if name == "fetch_page" and self.r_pending_url:
                self.r_fetches.append((self.r_pending_url, content))

        if self.r_stage < len(self.r_queries):
            q = self.r_queries[self.r_stage]
            self.r_stage += 1
            return self._call("web_search", {"query": q, "count": 5})

        if self.r_urls is None:
            self.r_urls = self._pick_urls()
        if self.r_urls:
            self.r_pending_url = self.r_urls.pop(0)
            return self._call("fetch_page", {"url": self.r_pending_url, "max_chars": 1200})
        if not self.r_ref:
            self.r_ref = True
            return self._call("read_skill_file", {
                "skill": "research_brief",
                "path": "references/source_quality.md"})
        return ChatResult(self._answer_research(), [])

    def _pick_urls(self):
        seen, out = set(), []
        for _, content in self.r_obs:
            for u in re.findall(r"https?://[^\s]+", content):
                u = u.rstrip("，。.,;；)")
                dom = urlparse(u).netloc.lower()
                if not dom or "bing.com" in dom or dom in seen:
                    continue
                seen.add(dom)
                out.append(u)
                if len(out) >= 2:
                    return out
        return out

    @staticmethod
    def _extract_results(text):
        lines = text.splitlines()
        items, i = [], 0
        while i < len(lines):
            m = re.match(r"\s*\d+\.\s+(.*)", lines[i])
            if not m:
                i += 1
                continue
            title, url, snippet = m.group(1).strip(), "", ""
            if i + 1 < len(lines) and "http" in lines[i + 1]:
                url = lines[i + 1].strip()
                i += 1
            if i + 1 < len(lines):
                snippet = lines[i + 1].strip()
                i += 1
            if url:
                items.append({"title": title, "url": url, "snippet": snippet})
            i += 1
        return items

    def _answer_research(self):
        results = []
        for name, content in self.r_obs:
            if name == "web_search":
                results.extend(self._extract_results(content))
        seen, rows = set(), []
        for r in results:
            if r["url"] in seen:
                continue
            seen.add(r["url"])
            rows.append(r)
        rows = rows[:5]
        fetched = {u for u, _ in self.r_fetches}

        lines = [f"# 调研简报：{self.topic}",
                 "范围：公开网络检索；未限定地域；离线 mock 不做语义归纳。", "",
                 "## 结论摘要"]
        for i, r in enumerate(rows[:3], 1):
            lines.append(f"- 检索材料：{r['title']} [{i}]")
        lines += ["", "## 证据表",
                  "| # | 结论/事实 | 来源 | 日期 | 摘录 | 链接 | 证据等级 |",
                  "|---|---|---|---|---|---|---|"]
        for i, r in enumerate(rows, 1):
            dom = urlparse(r["url"]).netloc
            date = re.search(r"\d{4}[-/年]\d{1,2}[-/月]\d{1,2}", r["snippet"])
            level = "单一来源（已读正文）" if r["url"] in fetched else "仅摘要（未核验）"
            snippet = r["snippet"].replace("|", " ")[:80]
            lines.append(f"| {i} | {r['title']} | {dom} | "
                         f"{date.group(0) if date else '未标注'} | {snippet} | "
                         f"{r['url']} | {level} |")
        lines += ["", "## 分歧与未证实",
                  "- 离线 mock 不做语义归纳：以上是检索到的候选取证材料，结论需人工或真模型综合。",
                  "- 标记「仅摘要（未核验）」的来源还没读正文，不能作为已核实依据。",
                  "- 若两个来源说法不一致，应在这里列出来源编号和矛盾点。", "",
                  "## 检索词"]
        for i, q in enumerate(self.r_queries, 1):
            lines.append(f"{i}. {q}")
        lines += ["", "## 下一步",
                  "- 对未核验来源补 fetch_page；需要时换检索词或回溯到原始出处。"]
        return "\n".join(lines)

    # ── 无技能时的通用路径 ──────────────────────────────────────────────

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
