"""Harness 运行入口：先加载技能，再调用该技能对应的采集流水线。

这是 week11 “技能索引常驻 + 正文按需加载”思路在本项目里的落点：
用户问题先经过 registry.match()，命中的 SKILL.md 正文才会进入本次运行上下文；
未命中技能就不猜测用户意图，直接报错要求换个说法或显式写技能名。
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path

from jobradar.models import Job
from jobradar.pipeline import collect

from .skill_loader import context_for


@dataclass
class HarnessRun:
    question: str
    skill: dict
    result: dict


class JobRadarHarness:
    def __init__(self, skills_dir: Path | None = None, outputs_root: Path | None = None):
        self.skills_dir = skills_dir
        self.outputs_root = outputs_root or Path(__file__).resolve().parent.parent / "outputs"

    def prepare(self, question: str) -> dict:
        context = context_for(question, self.skills_dir)
        if not context["loaded"]:
            raise RuntimeError(
                "没有匹配到技能。请使用“杭州 AI Agent 岗位 / 近一周招聘 / 近一个月招聘”等说法，"
                "或在问题里显式写出技能名 hangzhou_ai_agent_jobs。"
            )
        return context

    def run(
        self,
        question: str,
        *,
        periods: tuple[str, ...] = ("week",),
        today: date | None = None,
        pages: int = 1,
        output_root: Path | None = None,
        enrich: bool = True,
    ) -> HarnessRun:
        skill_context = self.prepare(question)
        result = collect(
            periods=periods,
            today=today,
            output_root=Path(output_root) if output_root else self.outputs_root,
            pages=pages,
            enrich=enrich,
        )
        return HarnessRun(question=question, skill=skill_context, result=result)

    def reprocess(
        self,
        question: str,
        jobs: list[Job],
        *,
        periods: tuple[str, ...] = ("week", "month"),
        today: date | None = None,
        output_root: Path | None = None,
        enrich: bool = True,
    ) -> HarnessRun:
        """用已保存的候选重新补全、筛选、写表，不重新搜索。"""
        skill_context = self.prepare(question)
        result = collect(
            periods=periods,
            today=today,
            output_root=Path(output_root) if output_root else self.outputs_root,
            jobs_override=jobs,
            enrich=enrich,
            force_enrich=True,
        )
        return HarnessRun(question=question, skill=skill_context, result=result)
