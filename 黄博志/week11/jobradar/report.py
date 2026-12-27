"""把岗位清单写成独立的表格文件：Markdown、CSV、XLSX，以及原始 JSON。"""

from __future__ import annotations

import csv
import json
from collections import Counter
from datetime import date, datetime, timedelta
from pathlib import Path

from .models import Job

PERIOD_LABEL = {"week": "近一周", "month": "近一个月"}
COLUMNS = [
    "序号",
    "岗位",
    "公司",
    "城市",
    "薪资",
    "经验",
    "学历",
    "发布日期",
    "日期口径",
    "来源",
    "链接",
    "证据摘要",
    "搜索词",
]
MARKDOWN_COLUMNS = 11  # 不含证据摘要、搜索词，避免 Markdown 表格过宽


def _cell(value: object) -> str:
    return str(value or "").replace("|", "\\|").replace("\n", " ").strip()


def _row(job: Job, number: int) -> list[str]:
    return [
        str(number),
        job.title,
        job.company,
        job.city,
        job.salary or "未披露",
        job.experience or "未披露",
        job.education or "未披露",
        job.posted_date.isoformat() if job.posted_date else "未披露",
        job.date_basis,
        job.source,
        job.url,
        job.evidence,
        job.search_query,
    ]


def _metadata(period: str, days: int, today: date, total: int, jobs: list[Job]) -> list[str]:
    start = today - timedelta(days=days)
    counts = Counter(job.source for job in jobs)
    source_text = "、".join(f"{name} {count} 条" for name, count in sorted(counts.items())) or "无"
    basis_counts = Counter(job.date_basis for job in jobs)
    basis_text = "；".join(
        f"{name} {count} 条" for name, count in sorted(basis_counts.items())
    ) or "无"
    return [
        f"- 统计日期：{today.isoformat()}",
        f"- 时间窗口：{period}，滚动 {days} 天（{start.isoformat()} 至 {today.isoformat()}）",
        f"- 命中数量：{total} 条（{source_text}）",
        f"- 日期口径：{basis_text}。猎聘岗位优先取详情页 JSON-LD 的 datePosted；"
        "BOSS直聘详情页有安全校验，保留 360 搜索索引日期。",
        "- 来源：360 搜索索引中的 BOSS直聘 / 猎聘公开岗位页；每条都保留详情页直链。",
        "- 使用建议：投递前打开链接核对岗位是否仍在招，并以详情页显示的时间为准。",
    ]


def write_markdown(
    path: Path,
    jobs: list[Job],
    *,
    period: str,
    days: int,
    today: date,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f"# 杭州 AI Agent 岗位（{PERIOD_LABEL.get(period, period)}）",
        "",
        *_metadata(period, days, today, len(jobs), jobs),
        "",
        "| " + " | ".join(COLUMNS[:MARKDOWN_COLUMNS]) + " |",
        "|" + "|".join(["---"] * MARKDOWN_COLUMNS) + "|",
    ]
    for number, job in enumerate(jobs, 1):
        values = _row(job, number)[:MARKDOWN_COLUMNS]
        values[10] = f"[打开岗位]({job.url})" if job.url else "未披露"
        lines.append("| " + " | ".join(_cell(value) for value in values) + " |")
    if not jobs:
        lines.append(
            "| - | 未检索到符合时间窗口和条件的岗位 | " + " | ".join(["-"] * 9) + " |"
        )
    lines += [
        "",
        "## 采集说明",
        "",
        "1. 岗位必须先通过杭州、AI Agent 相关性和时间窗口三项筛选，才会进入表格。",
        "2. 公司、薪资、经验、学历来自搜索摘要或猎聘详情页；缺失时写“未披露”，不推算。",
        "3. 同一岗位按详情页 URL 去重；多个搜索词命中时保留摘要更完整的一条。",
        "4. 本表是发现清单，不替代对招聘站点详情页的最终核验。",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def write_csv(path: Path, jobs: list[Job]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(COLUMNS)
        for number, job in enumerate(jobs, 1):
            writer.writerow(_row(job, number))
    return path


def write_json(
    path: Path,
    jobs: list[Job],
    *,
    period: str,
    days: int,
    today: date,
    all_candidates: list[Job] | None = None,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "meta": {
            "period": period,
            "days": days,
            "today": today.isoformat(),
            "count": len(jobs),
            "date_basis": "混合：猎聘详情页 datePosted + BOSS 搜索索引日期",
            "generated_at": datetime.now().isoformat(timespec="seconds"),
        },
        "jobs": [job.to_dict() for job in jobs],
        "candidate_count": len(all_candidates or []),
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def write_xlsx(path: Path, jobs: list[Job]) -> Path | None:
    try:
        from openpyxl import Workbook
        from openpyxl.styles import Alignment, Font, PatternFill
        from openpyxl.utils import get_column_letter
    except ImportError:
        return None
    path.parent.mkdir(parents=True, exist_ok=True)
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "岗位清单"
    sheet.append(COLUMNS)
    for cell in sheet[1]:
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = PatternFill("solid", fgColor="1F4E78")
        cell.alignment = Alignment(horizontal="center")
    for number, job in enumerate(jobs, 1):
        sheet.append(_row(job, number))
    widths = [6, 28, 28, 10, 18, 14, 10, 13, 30, 12, 46, 60, 36]
    for index, width in enumerate(widths, 1):
        sheet.column_dimensions[get_column_letter(index)].width = width
    sheet.freeze_panes = "A2"
    sheet.auto_filter.ref = sheet.dimensions
    workbook.save(path)
    return path


def write_reports(
    output_root: Path,
    jobs: list[Job],
    *,
    period: str,
    days: int,
    today: date,
    all_candidates: list[Job] | None = None,
) -> dict[str, Path | None]:
    folder = output_root / today.strftime("%Y%m%d") / period
    stem = f"hangzhou-ai-agent-jobs-{period}"
    return {
        "markdown": write_markdown(
            folder / f"{stem}.md", jobs, period=period, days=days, today=today
        ),
        "csv": write_csv(folder / f"{stem}.csv", jobs),
        "xlsx": write_xlsx(folder / f"{stem}.xlsx", jobs),
        "json": write_json(
            folder / f"{stem}.json",
            jobs,
            period=period,
            days=days,
            today=today,
            all_candidates=all_candidates,
        ),
    }
