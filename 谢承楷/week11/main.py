"""
Week 11 作业命令行主入口：运行 Skill + Harness 闭环。

示例：
    python main.py --target <目标项目目录> --skill-mode progressive --strategy externalize
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from common import llm_client
from harness.react import run_agent
from skills import registry as skill_registry
from tools.audit_tools import AuditToolProvider


def make_printer(verbose: bool = True):
    """生成事件回调，用于终端观察 Harness 每步账本与工具轨迹。"""

    def _on_event(ev: dict) -> None:
        if not verbose:
            return
        et = ev.get("type")
        if et == "ledger":
            print(f"\n[Step {ev['step']}] {ev['summary']}")
        elif et == "tool":
            status = "OK" if ev.get("ok") else "ERR"
            print(f"  -> 工具 {ev['tool']}({json.dumps(ev.get('args') or {}, ensure_ascii=False)}) [{status}, {ev['latency_ms']}ms]")
        elif et == "answer":
            print(f"\n[Step {ev['step']}] 模型给出最终报告（{ev['chars']} 字）")

    return _on_event


def main() -> int:
    parser = argparse.ArgumentParser(description="Week 11 Skill + Harness 本地项目体检与简历亮点提炼工具")
    parser.add_argument(
        "--target",
        default=str(Path(__file__).resolve().parent),
        help="要审计的本地项目目录（默认自检当前作业项目）",
    )
    parser.add_argument(
        "--query",
        default="",
        help="用户任务描述（留空时自动构造包含目标目录与简历体检关键词的请求）",
    )
    parser.add_argument(
        "--skill-mode",
        choices=("progressive", "no_skill", "full_skill"),
        default="progressive",
        help="Skill 加载模式：progressive（渐进披露）| no_skill（无技能基线）| full_skill（全量注入）",
    )
    parser.add_argument(
        "--strategy",
        choices=("none", "window", "truncate", "summary", "externalize"),
        default="externalize",
        help="上下文压缩策略（默认 externalize）",
    )
    parser.add_argument("--budget", type=int, default=5500, help="上下文输入预算（默认 5500 tokens）")
    parser.add_argument("--max-steps", type=int, default=8, help="ReAct 最大推理步数（默认 8）")
    parser.add_argument("--save-trace", default="", help="将完整运行轨迹与账本保存为 JSON 文件")
    parser.add_argument("--quiet", action="store_true", help="减少过程日志，仅输出最终报告")
    args = parser.parse_args()

    target_path = Path(args.target).resolve()
    query = args.query.strip() or (
        f"请对本地项目目录 `{target_path}` 做一次 GitHub 开源检查与项目体检，"
        f"并基于真实源码和实测数据帮我提炼可写入简历的 STAR 项目亮点。"
    )

    # 启动前预检模型配置，失败立即给出明确中文提示
    try:
        llm_client.get_client()
    except llm_client.LLMConfigError as e:
        print(f"[配置错误] {e}", file=sys.stderr)
        return 1

    if not args.quiet:
        print(f"=== Week 11 Skill & Harness Runner ===")
        print(f"模型底座：{llm_client.get_model()} | 模式：{args.skill_mode} | 上下文策略：{args.strategy}")
        print(f"可用技能：{[s['name'] for s in skill_registry.list_skills()]}")
        print(f"目标项目：{target_path}")

    provider = AuditToolProvider(default_target=str(target_path))
    result = run_agent(
        query,
        provider=provider,
        skill_mode=args.skill_mode,
        strategy=args.strategy,
        input_budget=args.budget,
        max_steps=args.max_steps,
        on_event=make_printer(verbose=not args.quiet),
    )

    print("\n" + "=" * 60)
    print("最终输出报告：")
    print("=" * 60)
    print(result["final_answer"])
    print("\n" + "-" * 60)
    print(
        f"汇总：耗时 {result['elapsed_ms']} ms | 步数 {result['steps_used']} ({result['finished_reason']}) | "
        f"实测 LLM Usage prompt={result['usage_total']['prompt']} completion={result['usage_total']['completion']}"
    )

    if args.save_trace:
        out_path = Path(args.save_trace)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"运行轨迹已保存至：{out_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
