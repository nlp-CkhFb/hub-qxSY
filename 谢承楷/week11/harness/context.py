"""
上下文管理器（五区块 Token 账本 + 四类压缩策略 + 工具结果外置句柄）。

对照第 11 周课程 `harness/context.py` 实现，突出：
1. 把每轮输入拆成固定 5 个区块统计：`system` / `tools` / `skills` / `memory` / `history`；
2. 仅压缩 `history`（对话轨迹），常驻的 `system / tools / skills / memory` 不参与压缩；
3. 支持 `none`、`window`、`truncate`、`summary`、`externalize` 五种策略，其中 `externalize`
   把早期工具结果存入 `ResultStore` 并换成句柄，配合 `recall_result` 按需取回。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Callable

STRATEGIES = ("none", "window", "truncate", "summary", "externalize")


class TokenCounter:
    """优先使用 tiktoken（cl100k_base），离线缺失时采用稳健的中英文字符估算。"""

    def __init__(self, model_hint: str = "cl100k_base"):
        self._enc = None
        try:
            import tiktoken

            try:
                self._enc = tiktoken.encoding_for_model(model_hint)
            except KeyError:
                self._enc = tiktoken.get_encoding("cl100k_base")
        except ImportError:
            self._enc = None

    def count(self, text: str) -> int:
        if not text:
            return 0
        if self._enc is not None:
            return len(self._enc.encode(text))
        # 保守字符估算：中文约 1.5 char/token，ASCII 约 3.5 char/token
        ascii_chars = sum(1 for ch in text if ord(ch) < 128)
        non_ascii = len(text) - ascii_chars
        return max(1, int(ascii_chars / 3.5 + non_ascii * 0.8))

    def count_tools(self, tools: list[dict] | None) -> int:
        if not tools:
            return 0
        return self.count(json.dumps(tools, ensure_ascii=False))


@dataclass
class Turn:
    """历史中的单条消息单元。"""

    role: str
    content: str
    kind: str = "chat"           # chat | tool_call | tool_result | summary
    tool_name: str = ""
    tool_call_id: str = ""
    tool_calls: list | None = None
    handle: str = ""


@dataclass
class Block:
    """上下文账本中的一个独立计费/计数分区。"""

    name: str
    tokens: int
    share: float
    preview: str = ""


@dataclass
class Ledger:
    """单次构建的完整上下文结构与 Token 账本。"""

    strategy: str
    input_budget: int
    trigger_threshold: int
    total_before: int
    total_after: int
    blocks: dict[str, Block]
    compaction: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "strategy": self.strategy,
            "input_budget": self.input_budget,
            "trigger_threshold": self.trigger_threshold,
            "total_before": self.total_before,
            "total_after": self.total_after,
            "blocks": {
                k: {"tokens": b.tokens, "share": round(b.share, 4)}
                for k, b in self.blocks.items()
            },
            "compaction": dict(self.compaction),
        }


class ResultStore:
    """工具大结果的外部暂存库，返回唯一句柄并支持检索/取回。"""

    def __init__(self):
        self._items: dict[str, tuple[str, str]] = {}
        self._seq = 0

    def put(self, tool_name: str, content: str) -> str:
        self._seq += 1
        handle = f"res_{self._seq:03d}"
        self._items[handle] = (tool_name, content)
        return handle

    def get(self, handle: str) -> tuple[str, str] | None:
        return self._items.get(handle)

    def list_handles(self) -> list[dict]:
        return [
            {"handle": h, "tool_name": name, "chars": len(txt)}
            for h, (name, txt) in self._items.items()
        ]


def _handle_turn(turn: Turn, handle: str) -> Turn:
    """生成替代长工具输出的轻量句柄消息，仅保留前 120 字提示。"""
    head = (turn.content or "").replace("\n", " ")[:120]
    brief = (
        f"[已外置工具输出 handle={handle}, tool={turn.tool_name}, 原长={len(turn.content)}字] "
        f"摘要前缀：{head}...（如需原文请调用 recall_result(handle=\"{handle}\")）"
    )
    return Turn(
        role=turn.role,
        content=brief,
        kind="tool_result",
        tool_name=turn.tool_name,
        tool_call_id=turn.tool_call_id,
        handle=handle,
    )


class ContextManager:
    """上下文装配与预算治理器。"""

    def __init__(
        self,
        *,
        strategy: str = "externalize",
        input_budget: int = 5500,
        trigger_ratio: float = 0.78,
        keep_recent: int = 2,
        counter: TokenCounter | None = None,
        summarizer: Callable[[str], str] | None = None,
    ):
        if strategy not in STRATEGIES:
            raise ValueError(f"未知压缩策略：{strategy}，可选 {STRATEGIES}")
        self.strategy = strategy
        self.input_budget = input_budget
        self.trigger = int(input_budget * trigger_ratio)
        self.keep_recent = keep_recent
        self.counter = counter or TokenCounter()
        self.summarizer = summarizer
        self.results = ResultStore()

    @staticmethod
    def _units(history: list[Turn]) -> list[list[int]]:
        """把历史切分成不可拆散的原子单元：单条消息，或一次 assistant tool_call + 全部 tool_result。"""
        units: list[list[int]] = []
        i, n = 0, len(history)
        while i < n:
            j = i + 1
            if history[i].role == "assistant" or history[i].role == "tool":
                while j < n and history[j].role == "tool":
                    j += 1
            units.append(list(range(i, j)))
            i = j
        return units

    def _tokens(self, turns: list[Turn]) -> int:
        return sum(self.counter.count(t.content) for t in turns)

    def _drop_until_fits(
        self,
        history: list[Turn],
        units: list[list[int]],
        fits: Callable[[list[Turn]], bool],
        over_hard: Callable[[list[Turn]], bool],
        fresh_ids: set[int] = frozenset(),
    ) -> tuple[list[Turn], int]:
        removed: set[int] = set()

        def left() -> list[Turn]:
            return [history[i] for i in range(len(history)) if i not in removed]

        def pinned(u: list[int]) -> bool:
            return len(u) == 1 and history[u[0]].role == "user"

        for u in units:
            if fits(left()):
                return left(), len(removed)
            if pinned(u) or any(id(history[i]) in fresh_ids for i in u):
                continue
            removed.update(u)

        for u in units:
            if fits(left()) or not over_hard(left()):
                break
            if pinned(u):
                continue
            removed.update(u)
        return left(), len(removed)

    def _externalize(
        self,
        history: list[Turn],
        fits: Callable[[list[Turn]], bool],
        over_hard: Callable[[list[Turn]], bool],
    ) -> tuple[list[Turn], dict]:
        cur = list(history)
        n = len(history)
        fresh_from = n
        while fresh_from > 0 and history[fresh_from - 1].kind == "tool_result":
            fresh_from -= 1

        def is_target(i: int) -> bool:
            t = history[i]
            return t.kind == "tool_result" and not t.handle

        externalized = 0
        for i in range(fresh_from):
            if fits(cur):
                break
            if is_target(i):
                t = history[i]
                cur[i] = _handle_turn(t, self.results.put(t.tool_name, t.content))
                externalized += 1

        fresh_ids = {id(history[i]) for i in range(max(fresh_from - 1, 0), n)} if fresh_from > 0 else set()
        for i in range(fresh_from, n):
            if over_hard(cur) and is_target(i):
                t = history[i]
                cur[i] = _handle_turn(t, self.results.put(t.tool_name, t.content))
                externalized += 1

        kept, dropped = self._drop_until_fits(cur, self._units(cur), fits, over_hard, fresh_ids)
        return kept, {"dropped": dropped, "externalized": externalized, "summarized": False}

    def _compact(self, history: list[Turn], fixed: dict[str, int]):
        if self.strategy == "none" or not history:
            return history, {}

        fixed_total = sum(fixed.values())

        def fits(turns: list[Turn]) -> bool:
            return fixed_total + self._tokens(turns) <= self.trigger

        if fits(history):
            return history, {}

        units = self._units(history)
        n = len(history)
        fresh_from = n
        while fresh_from > 0 and history[fresh_from - 1].kind == "tool_result":
            fresh_from -= 1
        fresh_ids = {id(history[i]) for i in range(max(fresh_from - 1, 0), n)} if fresh_from > 0 else set()

        def over_hard(turns: list[Turn]) -> bool:
            return fixed_total + self._tokens(turns) > self.input_budget

        if self.strategy == "window":
            calls = [u for u in units if any(history[i].role == "tool" for i in u)]
            first_keep = calls[-self.keep_recent][0] if self.keep_recent and len(calls) > self.keep_recent else 0
            keep = {i for i in range(len(history)) if i >= first_keep or history[i].role == "user"}
            shrunk = [history[i] for i in range(len(history)) if i in keep]
            dropped = len(history) - len(shrunk)
            kept, dropped_more = self._drop_until_fits(shrunk, self._units(shrunk), fits, over_hard, fresh_ids)
            return kept, {"dropped": dropped + dropped_more, "externalized": 0, "summarized": False}

        if self.strategy in ("truncate", "summary"):
            if self.strategy == "summary" and self.summarizer is not None:
                recent_ids = {id(u) for u in units[-self.keep_recent:]}
                old = [
                    u for u in units
                    if id(u) not in recent_ids and not (len(u) == 1 and history[u[0]].role == "user")
                ]
                if old:
                    text = "\n".join(f"{history[i].role}: {history[i].content}" for u in old for i in u)
                    summary = (self.summarizer(text) or "").strip() or "（摘要为空）"
                    keep_idx = [
                        i for u in units for i in u
                        if id(u) in recent_ids or (len(u) == 1 and history[u[0]].role == "user")
                    ]
                    kept = [Turn(role="system", content="【前情摘要】" + summary, kind="summary")]
                    kept += [history[i] for i in keep_idx]
                    dropped = sum(len(u) for u in old)
                    kept_units = self._units(kept)
                    kept, dropped_more = self._drop_until_fits(
                        kept, kept_units[1:] + kept_units[:1], fits, over_hard, fresh_ids
                    )
                    return kept, {"dropped": dropped + dropped_more, "externalized": 0, "summarized": True}

            kept, dropped = self._drop_until_fits(history, units, fits, over_hard, fresh_ids)
            return kept, {"dropped": dropped, "externalized": 0, "summarized": False}

        if self.strategy == "externalize":
            return self._externalize(history, fits, over_hard)

        return history, {}

    def build(
        self,
        *,
        system: str,
        tools: list[dict] | None = None,
        skills_index: str = "",
        memory_block: str = "",
        history: list[Turn] | None = None,
    ) -> tuple[list[dict], Ledger]:
        """组装发给模型的 messages 并产出五区块 Token 账本。"""
        hist = list(history or [])
        fixed_counts = {
            "system": self.counter.count(system),
            "tools": self.counter.count_tools(tools),
            "skills": self.counter.count(skills_index),
            "memory": self.counter.count(memory_block),
        }
        hist_before = self._tokens(hist)
        total_before = sum(fixed_counts.values()) + hist_before

        kept_hist, compaction = self._compact(hist, fixed_counts)
        hist_after = self._tokens(kept_hist)
        total_after = max(1, sum(fixed_counts.values()) + hist_after)

        sys_parts = [system.strip()]
        if skills_index.strip():
            sys_parts.append(skills_index.strip())
        if memory_block.strip():
            sys_parts.append(memory_block.strip())

        messages: list[dict] = [{"role": "system", "content": "\n\n".join(p for p in sys_parts if p)}]
        for t in kept_hist:
            msg: dict = {"role": t.role, "content": t.content}
            if t.role == "assistant" and t.tool_calls:
                msg["tool_calls"] = [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.function.name,
                            "arguments": tc.function.arguments,
                        },
                    }
                    for tc in t.tool_calls
                ]
            elif t.role == "tool" and t.tool_call_id:
                msg["tool_call_id"] = t.tool_call_id
            messages.append(msg)

        all_counts = {**fixed_counts, "history": hist_after}
        blocks = {
            k: Block(name=k, tokens=v, share=v / total_after)
            for k, v in all_counts.items()
        }
        ledger = Ledger(
            strategy=self.strategy,
            input_budget=self.input_budget,
            trigger_threshold=self.trigger,
            total_before=total_before,
            total_after=sum(all_counts.values()),
            blocks=blocks,
            compaction=compaction,
        )
        return messages, ledger

    @staticmethod
    def format_ledger(ledger: Ledger) -> str:
        """将账本格式化为一行易读摘要，方便命令行观察。"""
        b = ledger.blocks
        parts = " | ".join(
            f"{k}:{b[k].tokens}({b[k].share * 100:.1f}%)"
            for k in ("system", "tools", "skills", "memory", "history")
        )
        comp = f" 压缩={ledger.compaction}" if ledger.compaction else ""
        return f"[{ledger.strategy}] 总计 {ledger.total_after}/{ledger.input_budget} tok | {parts}{comp}"
