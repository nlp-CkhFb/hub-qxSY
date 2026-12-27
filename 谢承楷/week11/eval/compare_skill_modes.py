"""
Skill 渐进式披露对比评测脚本。

功能：
1. 静态账本测算：精确对比 `no_skill` / `progressive (Tier-1 索引)` / `full_skill (全量正文+参考)`
   在首轮 Prompt 中的 Skill Token 占用与整体压缩比例；
2. 真机对照实测（加 `--live` 参数）：调用本地 Qwen2.5-3B-Instruct-Q4_K_M 对指定项目目录
   依次执行 `no_skill`、`progressive`、`full_skill` 三种模式，记录工具调用序列、真实耗时、
   Token 用量以及输出是否遵循规范（含 4 段结构、证据引用与防编造表现）。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common import llm_client
from harness.context import ContextManager, TokenCounter, Turn
from harness.react import BASE_SYSTEM_PROMPT, run_agent
from skills import registry as skill_registry
from tools.audit_tools import AuditToolProvider


def measure_static_budgets(skill_name: str = "project_resume_audit") -> dict:
    """测算三层文档体积与启动阶段五区块 Token 对比。"""
    counter = TokenCounter()
    tier1 = skill_registry.index_block()
    tier2 = skill_registry.load(skill_name) or ""
    ref_hygiene = skill_registry.load_reference(skill_name, "hygiene_checklist.md") or ""
    ref_rubric = skill_registry.load_reference(skill_name, "resume_rubric.md") or ""
    full_bundle = skill_registry.load_full_bundle(skill_name)

    provider = AuditToolProvider()
    tools = provider.openai_tools()
    tools_no_skill = [
        t for t in tools if t["function"]["name"] not in ("load_skill", "read_skill_ref")
    ]

    ctx = ContextManager(strategy="none", input_budget=8192)
    sample_hist = [Turn(role="user", content="请对目标项目做开源体检并提炼简历 STAR 亮点。", kind="chat")]

    _, l_none = ctx.build(system=BASE_SYSTEM_PROMPT, tools=tools_no_skill, skills_index="", history=sample_hist)
    _, l_prog = ctx.build(system=BASE_SYSTEM_PROMPT, tools=tools, skills_index=tier1, history=sample_hist)
    _, l_full = ctx.build(system=BASE_SYSTEM_PROMPT, tools=tools, skills_index=full_bundle, history=sample_hist)

    t1_tok = counter.count(tier1)
    full_tok = counter.count(full_bundle)
    saving_pct = round((1 - t1_tok / max(1, full_tok)) * 100, 1)

    return {
        "tiers": {
            "tier1_index": {"chars": len(tier1), "tokens": t1_tok},
            "tier2_skill_md": {"chars": len(tier2), "tokens": counter.count(tier2)},
            "tier3_hygiene_ref": {"chars": len(ref_hygiene), "tokens": counter.count(ref_hygiene)},
            "tier3_rubric_ref": {"chars": len(ref_rubric), "tokens": counter.count(ref_rubric)},
            "full_bundle": {"chars": len(full_bundle), "tokens": full_tok},
            "skill_startup_saving_pct": saving_pct,
        },
        "startup_ledgers": {
            "no_skill": l_none.to_dict(),
            "progressive": l_prog.to_dict(),
            "full_skill": l_full.to_dict(),
        },
    }


def _score_answer(text: str, mode: str, tool_calls: list[dict]) -> dict:
    """检查回答的结构完整度、工具取证是否充分与事实克制性。"""
    markers = ["一句话定位", "开源合规", "STAR", "改进", "下一步"]
    hits = [m for m in markers if m in text]
    mentions_unmeasured = ("待实测" in text) or ("未发现" in text)
    scanned = any(tc["tool"] == "scan_project" and tc["ok"] for tc in tool_calls)
    return {
        "mode": mode,
        "answer_chars": len(text),
        "scanned_repo": scanned,
        "structure_hits": hits,
        "structure_hit_count": len(hits),
        "has_honest_marker": mentions_unmeasured,
    }


def run_live_comparison(target_dir: str, modes: tuple[str, ...], max_steps: int) -> list[dict]:
    """用本地 LLM 实跑多种 Skill 加载模式。"""
    llm_client.get_client()
    query = (
        f"请对本地项目 `{target_dir}` 做 GitHub 开源检查和项目体检，"
        f"并基于真实源码与文档帮我提炼可写入简历的 STAR 亮点（如果没有实测数字请写待实测）。"
    )
    results = []
    for mode in modes:
        print(f"\n>>> 开始真机实测模式：{mode} | 目标：{target_dir}")
        provider = AuditToolProvider(default_target=target_dir)
        res = run_agent(
            query,
            provider=provider,
            skill_mode=mode,
            strategy="externalize",
            input_budget=5500,
            max_steps=max_steps,
            on_event=lambda ev: print(
                f"  [step {ev.get('step')}] {ev.get('type')}: "
                f"{ev.get('tool', ev.get('summary', ev.get('chars', '')))}"
            ),
        )
        res["quality_check"] = _score_answer(res["final_answer"], mode, res["tool_calls"])
        results.append(res)
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description="Skill 渐进式披露对比评测")
    parser.add_argument("--target", default=str(ROOT), help="真机评测目标目录")
    parser.add_argument("--live", action="store_true", help="是否调用真实本地模型对比运行")
    parser.add_argument("--modes", default="no_skill,progressive,full_skill", help="逗号分隔的对比模式")
    parser.add_argument("--max-steps", type=int, default=7, help="每种模式最大步数")
    parser.add_argument("--out-dir", default=str(ROOT / "eval" / "outputs"), help="评测报告输出目录")
    args = parser.parse_args()

    static_stats = measure_static_budgets()
    print("=== 一、静态三层渐进式披露 Token 账本测算 ===")
    t = static_stats["tiers"]
    print(f"  Tier-1 (启动索引 index_block) : {t['tier1_index']['tokens']} tokens ({t['tier1_index']['chars']} chars)")
    print(f"  Tier-2 (SKILL.md 正文)         : {t['tier2_skill_md']['tokens']} tokens ({t['tier2_skill_md']['chars']} chars)")
    print(f"  Tier-3 (hygiene_checklist.md)  : {t['tier3_hygiene_ref']['tokens']} tokens ({t['tier3_hygiene_ref']['chars']} chars)")
    print(f"  Tier-3 (resume_rubric.md)      : {t['tier3_rubric_ref']['tokens']} tokens ({t['tier3_rubric_ref']['chars']} chars)")
    print(f"  全量技能包合计 (full_bundle)    : {t['full_bundle']['tokens']} tokens ({t['full_bundle']['chars']} chars)")
    print(f"  启动阶段 Skill Token 节省率     : {t['skill_startup_saving_pct']}%")

    payload = {"static": static_stats, "live_runs": []}
    if args.live:
        modes = tuple(m.strip() for m in args.modes.split(",") if m.strip())
        live_runs = run_live_comparison(args.target, modes, args.max_steps)
        payload["live_runs"] = live_runs

        print("\n=== 二、本地模型真机对比汇总 ===")
        for r in live_runs:
            q = r["quality_check"]
            tools_used = [tc["tool"] for tc in r["tool_calls"]]
            print(
                f"  - 模式={r['skill_mode']:11s} | 步数={r['steps_used']} ({r['finished_reason']}) | "
                f"耗时={r['elapsed_ms']:6d} ms | prompt={r['usage_total']['prompt']:5d} tok | "
                f"completion={r['usage_total']['completion']:4d} tok | 结构命中={q['structure_hit_count']}/5 | "
                f"工具={tools_used}"
            )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "compare_report.json"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n评测 JSON 已保存：{json_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
