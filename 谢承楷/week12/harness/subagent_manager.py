"""
一拖二异步 Subagent 管理器（依托 llama-server 多槽位并行推理）。

核心能力（对照第 12 周课程 Subagent 六大设计维度）：
1. 初始上下文：白纸状态启动，主 Agent 在 `task_desc` 中写全目标与目录路径，不复制父级冗余历史；
2. 生命周期：`spawn_subagent` 非阻塞立即返回 `task_id`，后台在 `ThreadPoolExecutor(max_workers=2)` 中真正并发跑；
   主 Agent 可在同一轮一次派生 2 个不同角色子代理，最后调 `wait_subagents` 统一回收；
3. 深度与并发护栏：硬限制 `depth = 1`（子代理工具列表隐藏 `spawn_subagent` 等派生工具），单轮同时并发上限默认 2 个；
4. 权限收窄：子代理只授予 `WorkspaceToolSet` 只读文件工具，不能写删改；
5. 全量事件回调：子代理每步推理、工具调用与结论实时流式写入统一轨迹看板。
"""

from __future__ import annotations

import json
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from typing import Callable

from common import llm_client
from harness.react import run_react_loop
from harness.tools import WorkspaceToolSet

SUBAGENT_SYSTEM_PROMPT = (
    "你是一个专注执行局部调研的后台子代理（Subagent）。回答全程使用简体中文。\n"
    "工具使用分工：\n"
    "- 查外部新闻、热点大事或实时信息 -> 调用 `web_search`（严禁用本地文件工具查新闻）；\n"
    "- 查本地项目文件或源码 -> 调用 `list_dir` / `read_file_lines` / `search_text`。\n"
    "核心准则：\n"
    "1. 必须先调用对应工具获取真实结果，禁止凭印象猜测或编造日期/数字；\n"
    "2. 收集够用证据后立即停手总结，回答控制在 350 字以内，条理清晰并保留日期或出处；\n"
    "3. 你没有权限再次派发子代理或修改文件，专注完成主代理交代的任务即可。"
)


class SubagentManager:
    """管理单个对话轮次（Run）内派发的异步后台子代理池。"""

    def __init__(
        self,
        *,
        default_root: str,
        max_concurrent: int = 2,
        subagent_max_steps: int = 4,
        chat_fn: Callable = llm_client.chat,
        emit_event: Callable[[dict], None] | None = None,
    ):
        self.default_root = default_root
        self.max_concurrent = max_concurrent
        self.subagent_max_steps = subagent_max_steps
        self.chat_fn = chat_fn
        self.emit_event = emit_event
        self._pool = ThreadPoolExecutor(max_workers=max_concurrent, thread_name_prefix="subagent")
        self._lock = threading.Lock()
        self._seq = 0
        self._tasks: dict[str, dict] = {}
        self._futures: dict[str, Future] = {}
        self._collected: set[str] = set()

    def openai_tools(self) -> list[dict]:
        return [
            {
                "type": "function",
                "function": {
                    "name": "spawn_subagent",
                    "description": (
                        "异步启动一个后台子代理执行独立只读调研任务，立即返回 task_id（不阻塞主代理）。"
                        "最多可连续调用 2 次同时派发两个不同分工的子代理并随后用 wait_subagents 回收。"
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "role": {"type": "string", "description": "子代理角色分工名称，如 目录侦察员 或 测试核查员"},
                            "task_desc": {"type": "string", "description": "写明子代理需要调研的目标内容与期望返回要点"},
                            "target_dir": {"type": "string", "description": "目标项目目录路径（留空使用默认工作区）"},
                        },
                        "required": ["role", "task_desc"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "check_subagents",
                    "description": "非阻塞查看已派发子代理的当前状态（running / completed / failed）及最新步骤。",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "task_ids": {
                                "type": "array",
                                "items": {"type": "string"},
                                "description": "要检查的 task_id 列表（留空查看全部）",
                            }
                        },
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "wait_subagents",
                    "description": "等待指定的（或全部运行中的）后台子代理完成，并取回它们的最终调研结果汇总。",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "task_ids": {
                                "type": "array",
                                "items": {"type": "string"},
                                "description": "需要等待并回收结果的 task_id 列表（留空等待全部活跃子代理）",
                            },
                            "timeout_sec": {"type": "integer", "description": "最长等待秒数（默认 90）"},
                        },
                    },
                },
            },
        ]

    def _emit_pool_event(self, payload: dict) -> None:
        if self.emit_event:
            self.emit_event(payload)

    def _run_one(self, task_id: str, role: str, task_desc: str, target_dir: str) -> dict:
        t0 = time.perf_counter()
        with self._lock:
            self._tasks[task_id]["status"] = "running"
            self._tasks[task_id]["started_at_ms"] = int(time.time() * 1000)

        self._emit_pool_event({
            "agent_id": task_id,
            "agent_label": role,
            "type": "subagent_status",
            "status": "running",
            "role": role,
            "task_desc": task_desc,
            "target_dir": target_dir,
        })

        # 子代理工具箱：仅授予只读工具，绝不暴露 spawn_subagent（严格 depth=1）
        sub_tools = WorkspaceToolSet(default_root=target_dir)

        def on_sub_event(ev: dict) -> None:
            if ev.get("type") == "llm_request":
                with self._lock:
                    self._tasks[task_id]["steps_used"] = ev.get("step", 0)
            elif ev.get("type") == "tool_call":
                with self._lock:
                    self._tasks[task_id]["tools_used"].append(ev.get("tool"))
            self._emit_pool_event(ev)

        user_prompt = (
            f"你的角色：{role}\n"
            f"调研目录：{target_dir}\n"
            f"具体任务：{task_desc}\n"
            "请先调只读工具查证真实内容，再给出 350 字以内的准确总结。"
        )
        try:
            res = run_react_loop(
                agent_id=task_id,
                agent_label=role,
                system_prompt=SUBAGENT_SYSTEM_PROMPT,
                messages_in=[{"role": "user", "content": user_prompt}],
                tools_schema=sub_tools.openai_tools(),
                tool_executor=sub_tools.call,
                max_steps=self.subagent_max_steps,
                max_tokens=550,
                chat_fn=self.chat_fn,
                emit_event=on_sub_event,
            )
            status = "failed" if res["finished_reason"] == "llm_error" else "completed"
            with self._lock:
                self._tasks[task_id].update({
                    "status": status,
                    "elapsed_ms": res["elapsed_ms"],
                    "steps_used": res["steps_used"],
                    "usage": res["usage_total"],
                    "summary": res["final_answer"],
                })
        except Exception as e:
            elapsed = int((time.perf_counter() - t0) * 1000)
            with self._lock:
                self._tasks[task_id].update({
                    "status": "failed",
                    "elapsed_ms": elapsed,
                    "summary": f"子代理执行异常：{e}",
                })

        with self._lock:
            snap = dict(self._tasks[task_id])

        self._emit_pool_event({
            "agent_id": task_id,
            "agent_label": role,
            "type": "subagent_status",
            "status": snap["status"],
            "role": role,
            "elapsed_ms": snap.get("elapsed_ms", 0),
            "steps_used": snap.get("steps_used", 0),
            "summary": snap.get("summary", ""),
        })
        return snap

    def has_running_subagents(self) -> list[str]:
        with self._lock:
            return [tid for tid, info in self._tasks.items() if info["status"] in ("queued", "running")]

    def uncollected_subagents(self) -> list[str]:
        """返回已派发但尚未被 wait_subagents 回收给主 Agent 的子代理 ID。"""
        with self._lock:
            return [tid for tid in self._tasks if tid not in self._collected]

    def snapshot_all(self) -> list[dict]:
        with self._lock:
            return [dict(v) for v in self._tasks.values()]

    def call(self, tool_name: str, args: dict) -> dict:
        t0 = time.perf_counter()

        def ok_json(obj: dict | list) -> dict:
            return {
                "ok": True,
                "content": json.dumps(obj, ensure_ascii=False, indent=2),
                "error_type": None,
                "latency_ms": int((time.perf_counter() - t0) * 1000),
            }

        def fail(msg: str, err_type: str = "tool_error") -> dict:
            return {
                "ok": False,
                "content": msg,
                "error_type": err_type,
                "latency_ms": int((time.perf_counter() - t0) * 1000),
            }

        if tool_name == "spawn_subagent":
            role = (args.get("role") or "调研子代理").strip()
            task_desc = (args.get("task_desc") or "").strip()
            if not task_desc:
                return fail("缺少必填参数 task_desc", "invalid_args")
            target_dir = (args.get("target_dir") or self.default_root).strip()

            with self._lock:
                active = [tid for tid, v in self._tasks.items() if v["status"] in ("queued", "running")]
                if len(active) >= self.max_concurrent:
                    return fail(
                        f"当前并发槽位已满（已有 {len(active)} 个运行中：{active}，一拖二上限为 {self.max_concurrent} 个）。"
                        "请先调用 wait_subagents 回收后再派生新任务。",
                        "concurrency_limit",
                    )
                self._seq += 1
                task_id = f"sub_{self._seq}"
                self._tasks[task_id] = {
                    "task_id": task_id,
                    "role": role,
                    "task_desc": task_desc,
                    "target_dir": target_dir,
                    "status": "queued",
                    "steps_used": 0,
                    "tools_used": [],
                    "elapsed_ms": 0,
                    "summary": "",
                }
                fut = self._pool.submit(self._run_one, task_id, role, task_desc, target_dir)
                self._futures[task_id] = fut

            self._emit_pool_event({
                "agent_id": task_id,
                "agent_label": role,
                "type": "subagent_status",
                "status": "queued",
                "role": role,
                "task_desc": task_desc,
                "target_dir": target_dir,
            })

            active_now = self.has_running_subagents()
            tip = (
                "已启动后台并发执行；可继续再派第 2 个子代理或自己查其他文件，全部派完后请调用 wait_subagents 回收结果。"
                if len(active_now) < self.max_concurrent
                else "当前 2 个并发子代理已全部在后台起飞，请调用 wait_subagents 等待并收集它们的结果。"
            )
            return ok_json({
                "task_id": task_id,
                "role": role,
                "status": "running",
                "hint": tip,
            })

        if tool_name == "check_subagents":
            ids = args.get("task_ids") or []
            snaps = self.snapshot_all()
            if ids:
                snaps = [s for s in snaps if s["task_id"] in ids]
            return ok_json({
                "subagents": [
                    {
                        "task_id": s["task_id"],
                        "role": s["role"],
                        "status": s["status"],
                        "steps_used": s["steps_used"],
                        "tools_used": s["tools_used"],
                    }
                    for s in snaps
                ]
            })

        if tool_name == "wait_subagents":
            ids = args.get("task_ids") or []
            timeout = max(5, int(args.get("timeout_sec") or 90))
            with self._lock:
                if ids:
                    valid_ids = [tid for tid in ids if tid in self._tasks]
                    if not valid_ids and self._tasks:
                        actual = list(self._tasks.keys())
                        return fail(
                            f"传入的 task_ids={ids} 不存在。当前实际已派发的子代理为 {actual}，"
                            "请不要在 spawn_subagent 同轮猜测 ID，请直接调用 wait_subagents() 等待全部。",
                            "invalid_task_ids",
                        )
                    target_ids = valid_ids
                else:
                    target_ids = list(self._tasks.keys())
                futs = {self._futures[tid]: tid for tid in target_ids if tid in self._futures}

            if not futs:
                return ok_json({"message": "当前没有需要等待的子代理任务", "results": []})

            results = []
            try:
                for fut in as_completed(list(futs.keys()), timeout=timeout):
                    results.append(fut.result())
            except TimeoutError:
                pass

            # 返回全部目标任务最新快照（含万一超时未完成者）
            with self._lock:
                for tid in target_ids:
                    if tid in self._tasks:
                        self._collected.add(tid)
                final_list = [
                    {
                        "task_id": tid,
                        "role": self._tasks[tid]["role"],
                        "status": self._tasks[tid]["status"],
                        "elapsed_ms": self._tasks[tid]["elapsed_ms"],
                        "steps_used": self._tasks[tid]["steps_used"],
                        "tools_used": self._tasks[tid]["tools_used"],
                        "summary": self._tasks[tid]["summary"] or "（仍在执行或超时）",
                    }
                    for tid in target_ids if tid in self._tasks
                ]
            return ok_json({"results": final_list})

        return fail(f"未知子代理管理工具：{tool_name}", "unknown_tool")

    def shutdown(self) -> None:
        self._pool.shutdown(wait=False)
