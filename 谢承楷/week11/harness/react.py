"""
ReAct Harness 执行循环。

核心职责：
1. 根据 Skill 模式（`progressive` 渐进式 / `no_skill` 无技能对照 / `full_skill` 全量注入对照）
   装配初始上下文与技能提示；
2. 驱动 `chat()` <-> 工具执行的多轮 ReAct 循环，确保每条 `assistant.tool_calls`
   后紧跟对应数量的 `tool` 消息，维护合法上下文；
3. 记录每一轮五区块 Token 账本、触发技能与工具调用轨迹，在触及步数上限时执行强制收口。
"""

from __future__ import annotations

import json
import time
from typing import Callable, Protocol

from common import llm_client
from harness.context import ContextManager, Turn
from skills import registry as skill_registry

BASE_SYSTEM_PROMPT = (
    "你是严谨的本地代码审计与简历提炼助手。回答全程使用简体中文。\n"
    "核心约束：\n"
    "1. 一切结论和量化数字必须来自工具真实返回，严禁凭空猜测或编造数字；找不到实测数据时写「待实测」。\n"
    "2. 若可用技能索引里有匹配当前任务的技能，请先调用 load_skill 加载其规程，再按规程调用工具收集证据。\n"
    "3. 同一类扫描发现合并归类即可，不要无意义重复罗列，信息收集够用后及时给出最终报告。"
)

DIRECT_SYSTEM_PROMPT = (
    "你是严谨的本地代码审计与简历提炼助手。回答全程使用简体中文。\n"
    "核心约束：\n"
    "1. 一切结论和量化数字必须来自工具真实返回，严禁凭空猜测或编造数字；找不到实测数据时写「待实测」。\n"
    "2. 请先调用项目扫描与文件读取工具收集真实证据，再按规范结构输出最终报告。\n"
    "3. 同一类扫描发现合并归类即可，不要无意义重复罗列。"
)


class ToolProvider(Protocol):
    name: str

    def openai_tools(self) -> list[dict]:
        ...

    def call(self, tool_name: str, args: dict) -> dict:
        ...


def _parse_args(raw) -> tuple[dict | None, str | None]:
    if isinstance(raw, dict):
        return raw, None
    try:
        obj = json.loads(raw or "{}")
        if isinstance(obj, dict):
            return obj, None
        return None, "工具参数必须是 JSON 对象"
    except json.JSONDecodeError as e:
        return None, f"工具参数 JSON 解析失败：{e}"


def run_agent(
    user_query: str,
    *,
    provider: ToolProvider,
    skill_mode: str = "progressive",
    skill_name: str = "project_resume_audit",
    strategy: str = "externalize",
    input_budget: int = 5500,
    max_steps: int = 8,
    chat_fn: Callable = llm_client.chat,
    on_event: Callable[[dict], None] | None = None,
) -> dict:
    """
    运行一次完整的 Skill + Harness ReAct 闭环。

    Args:
        skill_mode:
          - "progressive": Tier-1 index_block 进上下文，若命中 triggers 则提示优先调用 load_skill，按需读 Tier-2/Tier-3
          - "no_skill": 不挂载技能索引与 SKILL.md，作为基线对照
          - "full_skill": 把 SKILL.md + 全部 references 一次性硬塞进系统提示，用于测量 Token 膨胀
    """
    if skill_mode not in ("progressive", "no_skill", "full_skill"):
        raise ValueError(f"不支持的 skill_mode: {skill_mode}")

    t_start = time.perf_counter()
    tools_schema = provider.openai_tools()
    matched_skills: list[str] = []
    skills_block = ""
    system_prompt = BASE_SYSTEM_PROMPT

    if skill_mode == "progressive":
        skills_block = skill_registry.index_block()
        matched_skills = skill_registry.match(user_query)
        if matched_skills:
            skills_block += (
                f"\n[规则命中提示] 用户请求触发技能：{', '.join(matched_skills)}。"
                f"请先调用 load_skill(skill_name=\"{matched_skills[0]}\") 读取规程，再执行项目扫描与读取。"
            )
    elif skill_mode == "full_skill":
        full_text = skill_registry.load_full_bundle(skill_name)
        skills_block = f"## 已全量注入技能：{skill_name}\n{full_text}"
        matched_skills = [skill_name]
        system_prompt = DIRECT_SYSTEM_PROMPT
        tools_schema = [
            t for t in tools_schema
            if t["function"]["name"] not in ("load_skill", "read_skill_ref")
        ]
    else:
        # no_skill 模式屏蔽掉技能加载工具，做纯净基线对比
        system_prompt = DIRECT_SYSTEM_PROMPT
        tools_schema = [
            t for t in tools_schema
            if t["function"]["name"] not in ("load_skill", "read_skill_ref")
        ]

    ctx = ContextManager(strategy=strategy, input_budget=input_budget)
    # 若工具层支持 ResultStore 回调（recall_result），把 ctx.results 绑定过去
    if hasattr(provider, "bind_result_store"):
        provider.bind_result_store(ctx.results)

    history: list[Turn] = [Turn(role="user", content=user_query, kind="chat")]
    ledgers: list[dict] = []
    tool_trace: list[dict] = []
    usage_total = {"prompt": 0, "completion": 0}
    harness_interventions = 0
    final_answer = ""
    finished_reason = "completed"

    for step in range(1, max_steps + 1):
        messages, ledger = ctx.build(
            system=system_prompt,
            tools=tools_schema,
            skills_index=skills_block,
            history=history,
        )
        ledger_dict = ledger.to_dict()
        ledger_dict["step"] = step
        ledgers.append(ledger_dict)
        if on_event:
            on_event({"type": "ledger", "step": step, "summary": ctx.format_ledger(ledger)})

        msg, usage = chat_fn(messages, tools=tools_schema, temperature=0.0)
        usage_total["prompt"] += usage.get("prompt", 0)
        usage_total["completion"] += usage.get("completion", 0)

        tcs = getattr(msg, "tool_calls", None) or []
        content = (getattr(msg, "content", None) or "").strip()

        if not tcs:
            # Harness 取证门禁：若触发了项目审计技能但从未成功调用 scan_project，则拦截跳步并要求先扫描
            has_scanned = any(t["tool"] == "scan_project" and t["ok"] for t in tool_trace)
            if (
                "project_resume_audit" in matched_skills
                and not has_scanned
                and step < max_steps
            ):
                harness_interventions += 1
                history.append(Turn(role="assistant", content=content or "准备总结。", kind="chat"))
                history.append(Turn(
                    role="user",
                    content="你还没有调用 `scan_project` 扫描目标目录，禁止凭猜测输出。请现在先调用 `scan_project` 工具。",
                    kind="chat",
                ))
                if on_event:
                    on_event({"type": "intervention", "step": step, "reason": "missing_scan_project"})
                continue

            final_answer = content or "（模型返回为空）"
            history.append(Turn(role="assistant", content=final_answer, kind="chat"))
            if on_event:
                on_event({"type": "answer", "step": step, "chars": len(final_answer)})
            break

        history.append(Turn(role="assistant", content=content, kind="tool_call", tool_calls=tcs))
        for tc in tcs:
            fn_name = tc.function.name
            args, err = _parse_args(tc.function.arguments)
            if err:
                result = {"ok": False, "content": err, "error_type": "invalid_args", "latency_ms": 0}
            else:
                result = provider.call(fn_name, args or {})

            tool_trace.append({
                "step": step,
                "tool": fn_name,
                "args": args,
                "ok": result.get("ok", False),
                "latency_ms": result.get("latency_ms", 0),
                "preview": (result.get("content", "") or "")[:120],
            })
            if on_event:
                on_event({
                    "type": "tool",
                    "step": step,
                    "tool": fn_name,
                    "args": args,
                    "ok": result.get("ok", False),
                    "latency_ms": result.get("latency_ms", 0),
                })

            history.append(Turn(
                role="tool",
                content=result.get("content", ""),
                kind="tool_result",
                tool_name=fn_name,
                tool_call_id=tc.id,
            ))
    else:
        finished_reason = "forced_summary"
        forced_history = history + [
            Turn(
                role="user",
                content="步数已达上限，请立即基于目前已有工具结果输出最终报告，缺数据的部分标「待实测」。",
                kind="chat",
            )
        ]
        messages, ledger = ctx.build(
            system=system_prompt,
            tools=None,
            skills_index=skills_block,
            history=forced_history,
        )
        msg, usage = chat_fn(messages, tools=None, temperature=0.0)
        usage_total["prompt"] += usage.get("prompt", 0)
        usage_total["completion"] += usage.get("completion", 0)
        final_answer = (getattr(msg, "content", None) or "").strip()

    elapsed_ms = int((time.perf_counter() - t_start) * 1000)
    return {
        "skill_mode": skill_mode,
        "strategy": strategy,
        "matched_skills": matched_skills,
        "finished_reason": finished_reason,
        "steps_used": len(ledgers),
        "harness_interventions": harness_interventions,
        "elapsed_ms": elapsed_ms,
        "usage_total": usage_total,
        "first_step_ledger": ledgers[0] if ledgers else {},
        "last_step_ledger": ledgers[-1] if ledgers else {},
        "tool_calls": tool_trace,
        "final_answer": final_answer,
    }
