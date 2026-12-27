"""采集流水线：拉取候选 → 三项筛选 → 去重排序 → 写独立表格。"""

from __future__ import annotations

from datetime import date
from pathlib import Path

from .enrich import LiepinDetailEnricher
from .filters import dedupe, dedupe_key, filter_jobs, is_hangzhou, is_agent_job, in_window
from .models import Job
from .report import write_reports
from .sources.so360 import DEFAULT_QUERIES, So360Source

PERIOD_DAYS = {"week": 7, "month": 30}


def collect(
    *,
    periods: tuple[str, ...] = ("week",),
    today: date | None = None,
    output_root: Path,
    queries: list[tuple[str, str]] | None = None,
    pages: int = 1,
    source: So360Source | None = None,
    jobs_override: list[Job] | None = None,
    enrich: bool = True,
    enricher: LiepinDetailEnricher | None = None,
    force_enrich: bool = False,
) -> dict:
    """取搜索结果，补全猎聘详情，再对每个时间窗口分别筛选并输出。

    jobs_override 用于离线快照/测试，默认不联网也不补全。
    enrich=False 可关闭详情页补全（只用搜索摘要）。
    force_enrich=True 时，即使走 jobs_override 也补全详情页（离线复核已保存候选）。
    """
    today = today or date.today()
    for period in periods:
        if period not in PERIOD_DAYS:
            raise ValueError(f"不支持的周期：{period}，可选 {sorted(PERIOD_DAYS)}")
    source = source or So360Source()
    candidates_by_period: dict[str, list[Job]] = {}
    errors: list[str] = []
    if jobs_override is None:
        queries = queries or DEFAULT_QUERIES
        # 先用 month 取全量，再用 week 补索引较新的结果；搜索是发现层，
        # 最终是否入表仍由本地时间窗口筛选决定。
        if "month" in periods:
            candidates_by_period["month"] = dedupe(
                source.search(queries, pages=pages, today=today, time_range="month")
            )
            if source.last_error:
                errors.append(source.last_error)
        if "week" in periods:
            week_jobs: list[Job] = []
            if not source.blocked:
                week_jobs = source.search(
                    queries, pages=pages, today=today, time_range="week"
                )
                if source.last_error:
                    errors.append(source.last_error)
            candidates_by_period["week"] = dedupe(
                week_jobs + candidates_by_period.get("month", [])
            )
    else:
        override = list(jobs_override)
        for period in periods:
            candidates_by_period[period] = override

    all_candidates = dedupe(
        [job for jobs in candidates_by_period.values() for job in jobs]
    )
    if (jobs_override is None or force_enrich) and enrich and all_candidates:
        enricher = enricher or LiepinDetailEnricher()
        enricher.enrich(all_candidates)
        if enricher.last_error:
            errors.append(enricher.last_error)
    if enricher is not None and enricher.last_error and enricher.last_error not in errors:
        errors.append(enricher.last_error)

    # all_candidates 里的对象已被 enricher 原地替换，各 period 列表仍指向旧对象，
    # 所以筛选前先按 key 换回补全后的版本。
    enriched_by_key = {dedupe_key(job): job for job in all_candidates}
    for period, jobs in candidates_by_period.items():
        candidates_by_period[period] = [
            enriched_by_key.get(dedupe_key(job), job) for job in jobs
        ]

    results = {}
    for period in periods:
        days = PERIOD_DAYS[period]
        candidates = candidates_by_period.get(period, [])
        accepted = filter_jobs(candidates, days=days, today=today)
        paths = write_reports(
            output_root,
            accepted,
            period=period,
            days=days,
            today=today,
            all_candidates=candidates,
        )
        results[period] = {
            "days": days,
            "jobs": accepted,
            "paths": paths,
            "candidate_count": len(candidates),
            "rejected": {
                "not_hangzhou": sum(not is_hangzhou(job) for job in candidates),
                "not_agent": sum(not is_agent_job(job) for job in candidates),
                "out_of_window": sum(not in_window(job, days, today) for job in candidates),
            },
        }
    return {
        "today": today,
        "candidates": all_candidates,
        "source_error": "；".join(dict.fromkeys(errors)),
        "results": results,
    }
