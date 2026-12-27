from datetime import date

from jobradar.filters import dedupe, filter_jobs, in_window
from jobradar.models import Job
from jobradar.parse import (
    parse_boss_title,
    parse_date,
    parse_education,
    parse_experience,
    parse_liepin_title,
    parse_salary,
)

TODAY = date(2026, 12, 24)


def test_parse_date_formats():
    assert parse_date("2026-12-20 - 薪资:20-40K", TODAY)[0] == date(2026, 12, 20)
    assert parse_date("2026年12月20日", TODAY)[0] == date(2026, 12, 20)
    assert parse_date("12月20日 - 薪资", TODAY)[0] == date(2026, 12, 20)
    assert parse_date("3天前 - 薪资", TODAY)[0] == date(2026, 12, 21)
    assert parse_date("昨天 - 薪资", TODAY)[0] == date(2026, 12, 23)
    assert parse_date("正在招聘", TODAY)[0] is None


def test_cross_year_short_date_goes_to_last_year():
    assert parse_date("12月28日 - 薪资", date(2027, 1, 5))[0] == date(2026, 12, 28)


def test_title_salary_experience_education():
    title, company = parse_boss_title(
        "「AI Agent 开发工程师」_杭州某科技有限公司招聘-BOSS直聘"
    )
    assert title == "AI Agent 开发工程师"
    assert company == "杭州某科技有限公司"

    title, _ = parse_liepin_title(
        "【杭州 AI Agent 招聘】-某某科技 杭州招聘 信息-猎聘"
    )
    assert title == "AI Agent"

    evidence = "2026-12-20 - 薪资:25-45K 地点:杭州 要求:3-5年 学历:本科"
    assert parse_salary(evidence) == "25-45K"
    assert parse_experience(evidence) == "3-5年"
    assert parse_education(evidence) == "本科"


def _job(**overrides):
    base = dict(
        title="AI Agent 开发工程师",
        company="杭州某公司",
        city="杭州",
        posted_date=date(2026, 12, 20),
        source="BOSS直聘",
        url="https://m.zhipin.com/job_detail/abc.html",
        evidence="2026-12-20 - 薪资:25-45K 地点:杭州 要求:3-5年 学历:本科",
    )
    base.update(overrides)
    return Job(**base)


def test_time_window_boundary():
    assert in_window(_job(posted_date=date(2026, 12, 17)), 7, TODAY)
    assert in_window(_job(posted_date=date(2026, 12, 24)), 7, TODAY)
    assert not in_window(_job(posted_date=date(2026, 12, 16)), 7, TODAY)
    assert not in_window(_job(posted_date=None), 7, TODAY)


def test_filter_requires_hangzhou_agent_window_and_not_sales():
    good = _job(title="AI Agent 开发工程师")
    old = _job(title="智能体开发", posted_date=date(2026, 11, 1))
    other_city = _job(title="AI Agent 开发", company="北京公司", city="北京", evidence="北京 AI Agent")
    sales = _job(title="AI Agent 销售", evidence="2026-12-20 AI Agent 销售")
    missing_url = _job(title="智能体研发", url="")
    result = filter_jobs([good, old, other_city, sales, missing_url], days=30, today=TODAY)
    assert {job.title for job in result} == {"AI Agent 开发工程师", "智能体研发"}


def test_dedupe_keeps_longer_evidence():
    short = _job(evidence="2026-12-20 - 薪资:25-45K")
    long = _job(evidence="2026-12-20 - 薪资:25-45K 地点:杭州 要求:3-5年 学历:本科")
    result = dedupe([short, long])
    assert len(result) == 1
    assert result[0].evidence == long.evidence
