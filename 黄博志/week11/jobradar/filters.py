"""筛选与去重：时间窗口、杭州、AI Agent 相关性、重复岗位。"""

from __future__ import annotations

import re
from datetime import date, timedelta
from urllib.parse import urlparse

from .models import Job

AI_AGENT_RE = re.compile(
    r"ai\s*agent|aiagent|agentic|multi[-\s]?agent|多智能体|智能体|llm\s*agent|"
    r"agent\s*(?:开发|研发|算法|工程|工程师|专家|应用|平台|架构)|"
    r"(?:开发|研发|算法|工程|工程师|专家|应用|平台|架构)\s*[-—/]?\s*agent",
    re.I,
)
HANGZHOU_RE = re.compile(r"杭州|hangzhou", re.I)
NON_AGENT_SALES_RE = re.compile(r"销售|电话销售|房产中介|保险代理|外卖|配送员", re.I)


def is_agent_job(job: Job) -> bool:
    text = f"{job.title} {job.evidence}"
    return bool(AI_AGENT_RE.search(text)) and not NON_AGENT_SALES_RE.search(job.title)


def is_hangzhou(job: Job) -> bool:
    return bool(HANGZHOU_RE.search(f"{job.city} {job.title} {job.evidence}"))


def in_window(job: Job, days: int, today: date | None = None) -> bool:
    today = today or date.today()
    if job.posted_date is None:
        return False
    earliest = today - timedelta(days=days)
    return earliest <= job.posted_date <= today + timedelta(days=1)


def normalize_url(url: str) -> str:
    """去掉 utm 等查询参数，只保留稳定的岗位路径。"""
    if not url:
        return ""
    parsed = urlparse(url)
    path = parsed.path.rstrip("/")
    return f"{parsed.scheme}://{parsed.netloc}{path}"


def dedupe_key(job: Job) -> str:
    url = normalize_url(job.url)
    if url:
        return url.lower()
    title = re.sub(r"\s+", " ", job.title).strip().lower()
    company = re.sub(r"\s+", " ", job.company).strip().lower()
    return f"{job.source}|{company}|{title}"


def dedupe(jobs: list[Job]) -> list[Job]:
    """同一岗位只留证据最完整的一条，避免多个搜索词把同一职位重复入表。"""
    best: dict[str, Job] = {}
    for job in jobs:
        key = dedupe_key(job)
        old = best.get(key)
        if old is None or len(job.evidence) > len(old.evidence):
            best[key] = job
    return list(best.values())


def sort_jobs(jobs: list[Job]) -> list[Job]:
    return sorted(
        jobs,
        key=lambda job: (
            job.posted_date or date.min,
            job.source,
            job.company,
            job.title,
        ),
        reverse=True,
    )


def filter_jobs(
    jobs: list[Job],
    *,
    days: int,
    today: date | None = None,
    require_agent: bool = True,
    require_hangzhou: bool = True,
) -> list[Job]:
    out = []
    for job in jobs:
        if require_hangzhou and not is_hangzhou(job):
            continue
        if require_agent and not is_agent_job(job):
            continue
        if not in_window(job, days, today):
            continue
        out.append(job)
    return sort_jobs(dedupe(out))
