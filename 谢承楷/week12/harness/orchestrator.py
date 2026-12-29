"""
主 Agent 协调编排器与多轮会话运行时。

核心职责：
1. 维护多轮会话 `SessionStore`（保留 user/assistant 历史支持连续追问）；
2. 为每次用户提问启动异步 `RunRecord`，把主 Agent 与 2 个并发 Subagent 的全部实时事件写进队列，
   供 Web 端 SSE（EventSource）零延迟流式订阅与回放；
3. 协同 `WorkspaceToolSet` + `SubagentManager`，并挂载「未回收子代理拦截门禁」。
"""

from __future__ import annotations

import json
import queue
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable

from common import llm_client
from harness.react import run_react_loop
from harness.subagent_manager import SubagentManager
from harness.tools import WorkspaceToolSet

MAIN_SYSTEM_PROMPT = (
    "你是严谨的本地技术研发主协调 Agent（一拖二并发工作台）。回答全程使用简体中文。\n"
    "工具与分工：\n"
    "- 联网检索公开新闻/近期大事/外部知识 -> 使用 `web_search`（也可以派子代理去调用 `web_search`）；\n"
    "- 调研本地项目代码/文件夹 -> 使用 `list_dir` / `read_file_lines` / `search_text`；\n"
    "- 并行分派任务 -> 使用 `spawn_subagent` / `check_subagents` / `wait_subagents`（最多同时 2 个子代理）。\n"
    "工作准则：\n"
    "1. 简单打招呼或基于上一轮已有结果的追问直接回答，不必强行调工具；\n"
    "2. 需要从多个角度并行调研时（如分别查香港和澳门新闻、或并行查代码目录与测试），连续调用 spawn_subagent 派生 1~2 个明确分工的子代理；"
    "注意不要在同一轮猜测 task_id 提前调 wait_subagents，收到真实 task_id 后再调 wait_subagents() 回收汇总；\n"
    "3. 若任务是查新闻或外部实时事实时，提醒子代理使用 `web_search` 而非本地目录工具；一切结论与日期均须出自工具返回。"
)


class RunState:
    """单次用户提问对应的主从 Agent 运行实例及事件流缓冲。"""

    def __init__(self, run_id: str, session_id: str, query: str, target_dir: str):
        self.run_id = run_id
        self.session_id = session_id
        self.query = query
        self.target_dir = target_dir
        self.status = "running"        # running | completed | failed
        self.created_at_ms = int(time.time() * 1000)
        self.events: list[dict] = []
        self.subagents: list[dict] = []
        self.final_answer = ""
        self.summary: dict = {}
        self._lock = threading.Lock()
        self._subscribers: list[queue.Queue] = []

    def push_event(self, ev: dict) -> None:
        ev = {**ev, "wall_ms": int(time.time() * 1000)}
        with self._lock:
            ev["seq"] = len(self.events) + 1
            self.events.append(ev)
            subs = list(self._subscribers)
        for q in subs:
            q.put(ev)

    def subscribe(self) -> tuple[list[dict], queue.Queue]:
        q: queue.Queue = queue.Queue()
        with self._lock:
            backlog = list(self.events)
            self._subscribers.append(q)
        return backlog, q

    def unsubscribe(self, q: queue.Queue) -> None:
        with self._lock:
            if q in self._subscribers:
                self._subscribers.remove(q)

    def finish(self, *, status: str, final_answer: str, subagents: list[dict], summary: dict) -> None:
        with self._lock:
            self.status = status
            self.final_answer = final_answer
            self.subagents = subagents
            self.summary = summary
        self.push_event({
            "agent_id": "system",
            "agent_label": "系统",
            "type": "run_finished",
            "status": status,
            "final_answer": final_answer,
            "summary": summary,
            "subagents": subagents,
        })

    def to_dict(self) -> dict:
        with self._lock:
            return {
                "run_id": self.run_id,
                "session_id": self.session_id,
                "query": self.query,
                "target_dir": self.target_dir,
                "status": self.status,
                "created_at_ms": self.created_at_ms,
                "final_answer": self.final_answer,
                "summary": dict(self.summary),
                "subagents": list(self.subagents),
                "events": list(self.events),
            }


class WorkbenchService:
    """多轮会话与一拖二并发运行调度中心。"""

    def __init__(self, chat_fn: Callable = llm_client.chat):
        self.chat_fn = chat_fn
        self._lock = threading.Lock()
        self._sessions: dict[str, dict] = {}
        self._runs: dict[str, RunState] = {}
        self._runner_pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="run_main")

    def get_or_create_session(self, session_id: str | None = None) -> dict:
        sid = (session_id or "").strip() or f"sess_{uuid.uuid4().hex[:8]}"
        with self._lock:
            if sid not in self._sessions:
                self._sessions[sid] = {
                    "session_id": sid,
                    "messages": [],   # 仅保存精简的 user / assistant 历史用于多轮连续对话
                    "run_ids": [],
                }
            return self._sessions[sid]

    def reset_session(self, session_id: str | None = None) -> dict:
        sid = (session_id or "").strip() or f"sess_{uuid.uuid4().hex[:8]}"
        with self._lock:
            self._sessions[sid] = {"session_id": sid, "messages": [], "run_ids": []}
            return self._sessions[sid]

    def get_run(self, run_id: str) -> RunState | None:
        with self._lock:
            return self._runs.get(run_id)

    def get_session_state(self, session_id: str) -> dict:
        sess = self.get_or_create_session(session_id)
        with self._lock:
            run_ids = list(sess["run_ids"])
            messages = list(sess["messages"])
        runs = [self._runs[rid].to_dict() for rid in run_ids if rid in self._runs]
        return {"session_id": sess["session_id"], "messages": messages, "runs": runs}

    def start_chat_run(
        self,
        *,
        query: str,
        target_dir: str,
        session_id: str | None = None,
        max_steps: int = 8,
    ) -> RunState:
        sess = self.get_or_create_session(session_id)
        run_id = f"run_{uuid.uuid4().hex[:8]}"
        resolved_dir = str(Path(target_dir).resolve()) if target_dir else str(Path.cwd().resolve())
        run_state = RunState(run_id=run_id, session_id=sess["session_id"], query=query, target_dir=resolved_dir)

        with self._lock:
            self._runs[run_id] = run_state
            sess["run_ids"].append(run_id)
            # 复制历史上下文供本轮使用，并控制最近 8 条防本地上下文膨胀
            prior_messages = list(sess["messages"][-8:])

        self._runner_pool.submit(self._execute_run, run_state, prior_messages, max_steps)
        return run_state

    def _execute_run(self, run_state: RunState, prior_messages: list[dict], max_steps: int) -> None:
        ws_tools = WorkspaceToolSet(default_root=run_state.target_dir)
        sub_mgr = SubagentManager(
            default_root=run_state.target_dir,
            max_concurrent=2,
            subagent_max_steps=4,
            chat_fn=self.chat_fn,
            emit_event=run_state.push_event,
        )
        all_tools = sub_mgr.openai_tools() + ws_tools.openai_tools()
        sub_tool_names = {"spawn_subagent", "check_subagents", "wait_subagents"}

        def dispatch_tool(tool_name: str, args: dict) -> dict:
            if tool_name in sub_tool_names:
                return sub_mgr.call(tool_name, args)
            return ws_tools.call(tool_name, args)

        def guard_uncollected(step: int, tool_trace: list[dict]) -> str | None:
            pending = sub_mgr.uncollected_subagents()
            if pending:
                return (
                    f"你派发的后台子代理 {pending} 还没有通过 wait_subagents 回收结果，"
                    "请先调用 wait_subagents 取回子代理真实结论，再整合输出最终答案。"
                )
            return None

        user_msg = (
            f"[环境提示] 本地调研工作目录：`{run_state.target_dir}`（仅在查本地文件时使用；若查新闻/公开实时信息请使用 web_search）。\n"
            f"用户提问：{run_state.query}"
        )
        messages_in = prior_messages + [{"role": "user", "content": user_msg}]

        try:
            res = run_react_loop(
                agent_id="main",
                agent_label="主协调 Agent",
                system_prompt=MAIN_SYSTEM_PROMPT,
                messages_in=messages_in,
                tools_schema=all_tools,
                tool_executor=dispatch_tool,
                max_steps=max_steps,
                max_tokens=850,
                chat_fn=self.chat_fn,
                emit_event=run_state.push_event,
                completion_guard=guard_uncollected,
            )
            sub_snaps = sub_mgr.snapshot_all()
            status = "failed" if res["finished_reason"] == "llm_error" else "completed"
            summary = {
                "steps_used": res["steps_used"],
                "elapsed_ms": res["elapsed_ms"],
                "usage_total": res["usage_total"],
                "subagent_count": len(sub_snaps),
                "finished_reason": res["finished_reason"],
            }
            # 把本轮一问一答写入会话多轮记忆
            with self._lock:
                sess = self._sessions.get(run_state.session_id)
                if sess is not None and status == "completed":
                    sess["messages"].append({"role": "user", "content": run_state.query})
                    sess["messages"].append({"role": "assistant", "content": res["final_answer"]})
            run_state.finish(
                status=status,
                final_answer=res["final_answer"],
                subagents=sub_snaps,
                summary=summary,
            )
        except Exception as e:
            run_state.finish(
                status="failed",
                final_answer=f"工作台执行异常：{e}",
                subagents=sub_mgr.snapshot_all(),
                summary={"error": str(e)},
            )
        finally:
            sub_mgr.shutdown()
