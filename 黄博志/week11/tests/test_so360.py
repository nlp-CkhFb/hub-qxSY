from datetime import date

from jobradar.sources.so360 import So360Source

TODAY = date(2026, 12, 24)

SAMPLE_HTML = """
<html><body>
<ul>
<li class="res-list">
  <h3 class="res-title">
    <a data-mdurl="https://m.zhipin.com/job_detail/abc123.html">「AI Agent 开发工程师」_杭州某科技有限公司招聘-BOSS直聘</a>
  </h3>
  <p class="res-desc">2026-12-20 - 薪资:25-45K 地点:杭州 要求:3-5年 学历:本科</p>
</li>
<li class="res-list">
  <h3 class="res-title">
    <a data-mdurl="https://www.liepin.com/a/999.html">【杭州 智能体 招聘】-某某科技 杭州招聘 信息-猎聘</a>
  </h3>
  <p class="res-desc">2026-12-19 - 薪资:30-50K 地点:杭州 要求:3-5年 学历:硕士</p>
</li>
</ul>
</body></html>
"""


class FakeResponse:
    def __init__(self, text, status_code=200):
        self.text = text
        self.status_code = status_code

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


def test_parse_boss_and_liepin_pages():
    source = So360Source()
    jobs = source.parse(SAMPLE_HTML, query="site:zhipin.com 杭州 AI Agent 招聘", today=TODAY)
    assert len(jobs) == 2

    boss, liepin = jobs
    assert boss.source == "BOSS直聘"
    assert boss.title == "AI Agent 开发工程师"
    assert boss.company == "杭州某科技有限公司"
    assert boss.posted_date == date(2026, 12, 20)
    assert boss.salary == "25-45K"
    assert boss.experience == "3-5年"
    assert boss.education == "本科"
    assert boss.url == "https://m.zhipin.com/job_detail/abc123.html"
    assert "搜索索引日期" in boss.date_basis

    assert liepin.source == "猎聘"
    assert liepin.title == "智能体"
    assert liepin.company == "某某科技"
    assert liepin.posted_date == date(2026, 12, 19)
    assert liepin.education == "硕士"


def test_get_uses_adv_t_week_parameter():
    source = So360Source()
    urls = []

    def fake_get(url, timeout):
        urls.append(url)
        return FakeResponse("<html><body>no results</body></html>")

    source.session.get = fake_get
    html = source._get("杭州 AI Agent", time_range="week")
    assert html == "<html><body>no results</body></html>"
    assert "adv_t=w" in urls[0]


def test_block_page_stops_further_requests():
    source = So360Source(delay=0)
    calls = []

    def fake_get(url, timeout):
        calls.append(url)
        return FakeResponse("<html><title>访问异常页面</title></html>")

    source.session.get = fake_get
    jobs = source.search(
        queries=[("BOSS直聘", "site:zhipin.com 杭州 AI Agent 招聘")],
        time_range="week",
        today=TODAY,
    )
    assert jobs == []
    assert source.blocked is True
    assert "反爬" in source.last_error
    assert len(calls) == 1
