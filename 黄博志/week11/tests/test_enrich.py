import json
from dataclasses import replace
from datetime import date
from pathlib import Path
from uuid import uuid4

from jobradar.enrich import LiepinDetailEnricher
from jobradar.models import Job
from jobradar.pipeline import collect

DETAIL_HTML = """
<html><head>
<meta name="description" content="猎头顾问杭州招聘AI Agent工程师岗位，薪资25-40k·15薪,公司规模100-499人,岗位要求本科学历，3-5年相关经验" />
</head><body>
<script type="application/ld+json">
{json_ld}
</script>
</body></html>
"""


def test_parse_liepin_detail_jsonld():
    posting = {
        "@context": "https://schema.org",
        "@type": "JobPosting",
        "title": "AI Agent 工程师",
        "datePosted": "2026-12-20T10:00:00+08:00",
        "hiringOrganization": {"@type": "Organization", "name": "杭州某智能科技公司"},
        "jobLocation": {
            "@type": "Place",
            "address": {
                "@type": "PostalAddress",
                "addressLocality": "杭州",
                "streetAddress": "杭州",
            },
        },
        "baseSalary": {
            "@type": "MonetaryAmount",
            "currency": "CNY",
            "value": {
                "@type": "QuantitativeValue",
                "minValue": 25000.0,
                "maxValue": 40000.0,
                "unitText": "MONTH",
            },
        },
        "experienceRequirements": "3-5年",
        "educationRequirements": "本科",
    }
    html = DETAIL_HTML.replace("{json_ld}", json.dumps(posting, ensure_ascii=False))
    job = Job(
        title="AI Agent",
        company="未披露（猎头职位）",
        source="猎聘",
        url="https://www.liepin.com/a/123456.shtml",
        evidence="2026-12-10 - 薪资:未披露",
        posted_date=date(2026, 12, 10),
    )
    enriched = LiepinDetailEnricher().parse_detail(html, job)
    assert enriched.posted_date == date(2026, 12, 20)
    assert enriched.company == "杭州某智能科技公司"
    assert enriched.salary == "25-40k·15薪"
    assert enriched.experience == "3-5年"
    assert enriched.education == "本科"
    assert enriched.date_basis.startswith("猎聘详情页")
    assert "猎聘详情页发布日期" in enriched.evidence


def test_collect_filters_on_enriched_publish_date():
    original = Job(
        title="AI Agent 开发",
        company="杭州某公司",
        source="猎聘",
        url="https://www.liepin.com/a/987.shtml",
        posted_date=date(2026, 1, 1),
        evidence="2026-01-01 - 地点:杭州",
    )

    class FakeSource:
        last_error = ""
        blocked = False

        def search(self, queries, **kwargs):
            assert kwargs["time_range"] == "week"
            return [original]

    class FakeEnricher:
        last_error = ""

        def enrich(self, jobs):
            jobs[:] = [
                replace(job, posted_date=date(2026, 12, 20), date_basis="详情页发布日期")
                for job in jobs
            ]
            return jobs

    output_root = Path(__file__).resolve().parent / "_artifacts" / uuid4().hex
    result = collect(
        periods=("week",),
        today=date(2026, 12, 24),
        output_root=output_root,
        source=FakeSource(),
        enricher=FakeEnricher(),
    )
    assert [job.title for job in result["results"]["week"]["jobs"]] == ["AI Agent 开发"]
    assert result["results"]["week"]["jobs"][0].posted_date == date(2026, 12, 20)
