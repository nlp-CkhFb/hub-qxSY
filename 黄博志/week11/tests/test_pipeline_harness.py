import uuid
from datetime import date
from pathlib import Path

import pytest

from harness import JobRadarHarness
from harness.skill_loader import context_for, list_skills
from jobradar.models import Job
from jobradar.pipeline import collect

TODAY = date(2026, 12, 24)


def make_job(title, posted, source="BOSS直聘", url=None):
    return Job(
        title=title,
        company="杭州某公司",
        city="杭州",
        posted_date=posted,
        source=source,
        url=url or f"https://example.com/job/{title}",
        evidence=f"{posted.isoformat()} - 薪资:20-40K 地点:杭州 要求:1-3年 学历:本科",
    )


def test_collect_writes_separate_week_and_month_tables():
    # 不使用 pytest.tmp_path：部分 Windows 沙箱会把 tempfile 创建的目录锁住，
    # 这里把它放在项目内的临时目录，运行后由维护者清理。
    output_root = Path(__file__).resolve().parent / "_artifacts" / uuid.uuid4().hex
    jobs = [
        make_job("AI Agent 开发工程师", date(2026, 12, 23)),
        make_job("智能体平台工程师", date(2026, 12, 1)),
        make_job("AI Agent 专家", date(2026, 10, 1)),
        make_job("销售代表", date(2026, 12, 23)),
    ]
    result = collect(
        periods=("week", "month"),
        today=TODAY,
        output_root=output_root,
        jobs_override=jobs,
    )

    week = result["results"]["week"]
    month = result["results"]["month"]
    assert [job.title for job in week["jobs"]] == ["AI Agent 开发工程师"]
    assert {job.title for job in month["jobs"]} == {
        "AI Agent 开发工程师",
        "智能体平台工程师",
    }
    for period in ("week", "month"):
        paths = result["results"][period]["paths"]
        assert paths["markdown"].exists()
        assert paths["csv"].exists()
        assert paths["json"].exists()
        assert paths["markdown"].parent.name == period
        assert paths["markdown"].read_text(encoding="utf-8").count("|") >= 10


def test_skill_registry_and_harness_prepare():
    skills = list_skills()
    assert any(skill["name"] == "hangzhou_ai_agent_jobs" for skill in skills)

    ctx = context_for("帮我找杭州近一个月发布的 AI Agent 岗位")
    assert "hangzhou_ai_agent_jobs" in ctx["loaded"]
    assert "目标与固定条件" in ctx["body"]

    harness = JobRadarHarness()
    prepared = harness.prepare("杭州 智能体 招聘 近一周")
    assert prepared["loaded"] == ["hangzhou_ai_agent_jobs"]


def test_harness_rejects_unmatched_question():
    with pytest.raises(RuntimeError):
        JobRadarHarness().prepare("今天天气怎么样")
