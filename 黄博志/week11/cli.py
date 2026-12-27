"""命令行入口：由 harness 加载技能，再执行采集并写出独立表格。"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

from harness import JobRadarHarness, index_block, list_skills
from jobradar.models import Job

PROJECT_ROOT = Path(__file__).resolve().parent


def _periods(value: str) -> tuple[str, ...]:
    return ("week", "month") if value == "all" else (value,)


def cmd_skills(args: argparse.Namespace) -> int:
    skills = list_skills()
    print("已安装技能：")
    for skill in skills:
        print(f"- {skill['name']} | {skill['description']}")
    print()
    print(index_block())
    if args.show_body:
        for skill in skills:
            print("\n" + "=" * 72)
            print(skill["body"])
    return 0


def cmd_collect(args: argparse.Namespace) -> int:
    today = date.fromisoformat(args.today) if args.today else date.today()
    harness = JobRadarHarness(outputs_root=Path(args.out).resolve())
    try:
        run = harness.run(
            args.question,
            periods=_periods(args.period),
            today=today,
            pages=args.pages,
            enrich=not args.no_enrich,
        )
    except RuntimeError as exc:
        print(f"技能加载失败：{exc}", file=sys.stderr)
        return 2

    _print_run(run, show_skill=args.show_skill)
    return 0


def _print_run(run, *, show_skill: bool = False) -> None:
    print("harness 已加载技能：" + "、".join(run.skill["loaded"]))
    if show_skill:
        print(run.skill["body"])
        print("-" * 72)
    result = run.result
    if result["source_error"]:
        print(f"警告：搜索源出现错误 {result['source_error']}", file=sys.stderr)
    print(
        f"候选 {len(result['candidates'])} 条；统计日期 {result['today'].isoformat()}；"
        "日期优先取猎聘详情页 datePosted，BOSS 保留搜索索引日期"
    )
    for period, item in result["results"].items():
        paths = item["paths"]
        print(f"\n[{period}] 命中 {len(item['jobs'])} 条")
        for kind in ("markdown", "csv", "xlsx", "json"):
            path = paths.get(kind)
            if path:
                print(f"  {kind:8s} {path}")
            else:
                print(f"  {kind:8s} 未生成（缺少可选依赖）")


def cmd_reprocess(args: argparse.Namespace) -> int:
    """读取已保存的 JSON 候选，重新补全详情页、筛选并写表。"""
    today = date.fromisoformat(args.today) if args.today else date.today()
    jobs: list[Job] = []
    for item in args.input:
        payload = json.loads(Path(item).read_text(encoding="utf-8"))
        jobs.extend(Job.from_dict(job) for job in payload.get("jobs", []))
    if not jobs:
        print("输入文件里没有 jobs 候选", file=sys.stderr)
        return 2
    harness = JobRadarHarness(outputs_root=Path(args.out).resolve())
    try:
        run = harness.reprocess(
            args.question,
            jobs,
            periods=_periods(args.period),
            today=today,
            enrich=not args.no_enrich,
        )
    except RuntimeError as exc:
        print(f"技能加载失败：{exc}", file=sys.stderr)
        return 2
    _print_run(run, show_skill=args.show_skill)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="杭州 AI Agent 岗位采集器（由 harness 加载技能）"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    skills = sub.add_parser("skills", help="列出项目内技能")
    skills.add_argument("--show-body", action="store_true", help="同时打印技能正文")
    skills.set_defaults(func=cmd_skills)

    collect = sub.add_parser("collect", help="采集岗位并写独立表格")
    collect.add_argument(
        "--period", choices=["week", "month", "all"], default="all", help="时间窗口"
    )
    collect.add_argument(
        "--today",
        default="",
        help="以指定日期为“今天”，格式 YYYY-MM-DD；默认本机日期",
    )
    collect.add_argument("--pages", type=int, default=1, help="每个搜索词翻几页，默认 1")
    collect.add_argument(
        "--no-enrich",
        action="store_true",
        help="不打开猎聘详情页补全真实发布日期/公司/薪资，只用搜索摘要",
    )
    collect.add_argument("--out", default=str(PROJECT_ROOT / "outputs"), help="输出目录")
    collect.add_argument(
        "--question",
        default="帮我找杭州近一周和近一个月发布的 AI Agent 岗位",
        help="用于触发 harness 技能匹配的用户问题",
    )
    collect.add_argument("--show-skill", action="store_true", help="打印本次加载的技能正文")
    collect.set_defaults(func=cmd_collect)

    reprocess = sub.add_parser(
        "reprocess", help="从已保存的 JSON 候选重新补全详情页并写表（不重新搜索）"
    )
    reprocess.add_argument("input", nargs="+", help="collect 产出的 JSON 文件，可多个")
    reprocess.add_argument(
        "--period", choices=["week", "month", "all"], default="all", help="时间窗口"
    )
    reprocess.add_argument("--today", default="", help="以指定日期为“今天”，格式 YYYY-MM-DD")
    reprocess.add_argument(
        "--no-enrich",
        action="store_true",
        help="不打开猎聘详情页，只用 JSON 里已有的日期/字段",
    )
    reprocess.add_argument("--out", default=str(PROJECT_ROOT / "outputs"), help="输出目录")
    reprocess.add_argument(
        "--question",
        default="帮我复核杭州近一周和近一个月的 AI Agent 岗位",
        help="用于触发 harness 技能匹配的用户问题",
    )
    reprocess.add_argument("--show-skill", action="store_true", help="打印本次加载的技能正文")
    reprocess.set_defaults(func=cmd_reprocess)
    return parser


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
