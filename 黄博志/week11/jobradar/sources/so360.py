"""通过 360 搜索发现 BOSS直聘 / 猎聘 的公开招聘页。

为什么把搜索作为发现层：
1. BOSS 和猎聘的搜索页/接口有登录或反爬校验，requests 直接取会被拦住；
2. 360 对这两个站点的公开岗位详情页有索引，且结果里直接给出 data-mdurl 和摘要；
3. 摘要中有日期、薪资、经验、学历、地点，足以先产出可核验的发现清单。
4. 每个岗位都保留原始详情页 URL，真实发布时间需要再打开详情页复核。

这里绝不伪装成实时抓取：date_basis 明确标成“搜索索引日期”。
"""

from __future__ import annotations

import random
import re
import time
from datetime import date, datetime
from urllib.parse import urlencode, urlparse

import requests
from bs4 import BeautifulSoup

from ..models import Job
from ..parse import (
    clean_space,
    parse_boss_title,
    parse_date,
    parse_education,
    parse_experience,
    parse_liepin_title,
    parse_salary,
)

SO360_URL = "https://www.so.com/s"
# 360 搜索的时间筛选参数不是数字：day=d / week=w / month=m / year=y
TIME_RANGE = {"week": "w", "month": "m"}
BLOCK_MARKERS = ("访问异常页面", "qcaptcha.so.com", "请输入验证码")
USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0 Safari/537.36"
)

DEFAULT_QUERIES = [
    ("BOSS直聘", "site:zhipin.com 杭州 AI Agent 招聘"),
    ("BOSS直聘", "site:zhipin.com 杭州 智能体 招聘"),
    ("BOSS直聘", "site:zhipin.com 杭州 Agent 开发 招聘"),
    ("猎聘", "site:liepin.com 杭州 AI Agent 招聘"),
    ("猎聘", "site:liepin.com 杭州 智能体 招聘"),
    ("猎聘", "site:liepin.com 杭州 Agent 开发 招聘"),
]


def _source_of(url: str, site_text: str = "") -> str:
    host = (urlparse(url).netloc or site_text).lower()
    if "zhipin.com" in host:
        return "BOSS直聘"
    if "liepin.com" in host:
        return "猎聘"
    return ""


class So360Source:
    def __init__(self, *, delay: float = 1.5, timeout: int = 25, retries: int = 2):
        self.delay = delay
        self.timeout = timeout
        self.retries = retries
        self.session = requests.Session()
        self.session.trust_env = False
        self.session.proxies = {"http": None, "https": None}
        self.session.headers.update(
            {
                "User-Agent": USER_AGENT,
                "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
                "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.6",
            }
        )
        self.last_error = ""
        self.blocked = False

    def _get(self, query: str, page: int = 1, time_range: str = "month") -> str:
        if self.blocked:
            return ""
        params = {"q": query, "adv_t": TIME_RANGE[time_range]}
        if page > 1:
            params["pn"] = page - 1
        url = f"{SO360_URL}?{urlencode(params)}"
        last: Exception | None = None
        for attempt in range(self.retries + 1):
            try:
                response = self.session.get(url, timeout=self.timeout)
                if response.status_code == 429 or any(
                    marker in response.text for marker in BLOCK_MARKERS
                ):
                    # 换 IP/换 query 只会加重风控，遇到验证页立刻停手。
                    self.blocked = True
                    self.last_error = (
                        "360 搜索触发反爬（访问异常/验证码页），已停止后续查询；"
                        "请等待一段时间后重试"
                    )
                    return ""
                response.raise_for_status()
                return response.text
            except Exception as exc:  # 仅网络类错误重试
                last = exc
                if attempt < self.retries:
                    time.sleep(self.delay * (attempt + 1) + random.random())
        self.last_error = f"{type(last).__name__}: {last}"
        return ""

    def search(
        self,
        queries: list[tuple[str, str]] | None = None,
        *,
        pages: int = 1,
        today: date | None = None,
        time_range: str = "month",
    ) -> list[Job]:
        if time_range not in TIME_RANGE:
            raise ValueError(f"不支持的时间范围：{time_range}，可选 {sorted(TIME_RANGE)}")
        queries = queries or DEFAULT_QUERIES
        jobs: list[Job] = []
        for index, (expected_source, query) in enumerate(queries):
            for page in range(1, pages + 1):
                html = self._get(query, page, time_range=time_range)
                if html:
                    jobs.extend(self.parse(html, query, expected_source, today=today))
                elif self.blocked:
                    return jobs
                if index < len(queries) - 1 or page < pages:
                    time.sleep(self.delay + random.random() * 0.8)
        return jobs

    def parse(
        self,
        html: str,
        query: str = "",
        expected_source: str = "",
        *,
        today: date | None = None,
    ) -> list[Job]:
        soup = BeautifulSoup(html, "html.parser")
        jobs: list[Job] = []
        seen: set[str] = set()
        for item in soup.select("li.res-list"):
            link = item.select_one("h3 a")
            if not link:
                continue
            href = link.get("data-mdurl") or link.get("href") or ""
            source = _source_of(href) or expected_source
            if not source:
                continue
            raw_title = clean_space(link.get_text(" ", strip=True))
            desc_node = item.select_one("[data-result-summary]") or item.select_one("p.res-desc")
            evidence = clean_space(desc_node.get_text(" ", strip=True) if desc_node else "")
            date_node = item.select_one("p.res-desc .g-c-gray")
            date_text_full = clean_space(date_node.get_text(" ", strip=True) if date_node else evidence)
            posted, date_text = parse_date(date_text_full, today=today)
            if posted is None:
                posted, date_text = parse_date(evidence, today=today)
            title, company = (
                parse_boss_title(raw_title)
                if source == "BOSS直聘"
                else parse_liepin_title(raw_title)
            )
            job = Job(
                title=title,
                company=company or "未披露",
                city="杭州" if "杭州" in f"{raw_title} {evidence}" else "",
                salary=parse_salary(evidence),
                experience=parse_experience(evidence),
                education=parse_education(evidence),
                posted_date=posted,
                date_text=date_text,
                date_basis="360搜索索引日期（非站点实时发布时间）",
                source=source,
                url=href,
                evidence=evidence,
                search_query=query,
                collected_at=datetime.now(),
                source_site=urlparse(href).netloc,
                raw_title=raw_title,
            )
            key = job.url.lower()
            if key in seen:
                continue
            seen.add(key)
            jobs.append(job)
        return jobs
