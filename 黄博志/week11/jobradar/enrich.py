"""用猎聘公开详情页补全岗位发布日期和字段。

搜索引擎摘要里的日期是索引/更新时间，不等于岗位发布时间。猎聘详情页的
JSON-LD（schema.org JobPosting）直接给出 datePosted、公司、薪资、经验、学历，
所以对猎聘候选做一次轻量补全；BOSS 详情页有安全校验，拿不到时保留摘要口径。
"""

from __future__ import annotations

import json
import random
import re
import time
from dataclasses import replace
from datetime import date, datetime
from urllib.parse import urlparse

import requests
from bs4 import BeautifulSoup

from .models import Job
from .parse import clean_space

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0 Safari/537.36"
)
LIEPIN_DETAIL_RE = re.compile(r"liepin\.com/a/(\d+)\.shtml", re.I)
BLOCK_MARKERS = ("安全验证", "访问异常", "请输入验证码")


def _posted_date(value: str) -> date | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).date()
    except ValueError:
        match = re.match(r"(\d{4}-\d{2}-\d{2})", value)
        return date.fromisoformat(match.group(1)) if match else None


def _salary_from_jsonld(base_salary: dict) -> str:
    value = (base_salary or {}).get("value") or {}
    low = value.get("minValue")
    high = value.get("maxValue")
    unit = str(value.get("unitText") or "").upper()
    if low is None and high is None:
        return ""
    numbers = [int(float(v)) for v in (low, high) if v is not None]
    if unit == "YEAR":
        nums = [round(number / 10000) for number in numbers]
        suffix = "万/年"
    else:
        nums = [round(number / 1000) for number in numbers]
        suffix = "K"
    if len(nums) == 2 and nums[0] != nums[1]:
        return f"{nums[0]}-{nums[1]}{suffix}"
    return f"{nums[0]}{suffix}"


class LiepinDetailEnricher:
    def __init__(self, *, delay: float = 0.6, timeout: int = 15, retries: int = 1):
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
        self.enriched_count = 0

    def _fetch(self, url: str) -> str:
        if self.blocked:
            return ""
        last: Exception | None = None
        for attempt in range(self.retries + 1):
            try:
                response = self.session.get(url, timeout=self.timeout)
                if response.status_code in (403, 429) or any(
                    marker in response.text for marker in BLOCK_MARKERS
                ):
                    self.blocked = True
                    self.last_error = "猎聘详情页触发安全校验，已停止补全；保留搜索摘要字段"
                    return ""
                response.raise_for_status()
                return response.text
            except Exception as exc:
                last = exc
                if attempt < self.retries:
                    time.sleep(self.delay * (attempt + 1) + random.random())
        self.last_error = f"猎聘详情页补全失败 {type(last).__name__}: {last}"
        return ""

    def parse_detail(self, html: str, job: Job) -> Job:
        soup = BeautifulSoup(html, "html.parser")
        posting: dict | None = None
        for script in soup.find_all("script", type="application/ld+json"):
            text = script.string or script.get_text() or ""
            try:
                data = json.loads(text)
            except (TypeError, ValueError):
                continue
            items = data if isinstance(data, list) else [data]
            for item in items:
                if isinstance(item, dict) and item.get("@type") == "JobPosting":
                    posting = item
                    break
            if posting:
                break
        if not posting:
            return job

        meta = soup.find("meta", attrs={"name": "description"})
        description = meta.get("content", "") if meta else ""
        salary_match = re.search(r"薪资([^,，]+)", description)
        salary = clean_space(salary_match.group(1)) if salary_match else _salary_from_jsonld(
            posting.get("baseSalary") or {}
        )
        organization = posting.get("hiringOrganization") or {}
        address = ((posting.get("jobLocation") or {}).get("address") or {})
        posted = _posted_date(str(posting.get("datePosted") or ""))
        extra = {
            **job.extra,
            "detail_source": "liepin-jsonld",
            "detail_published_at": posting.get("datePosted", ""),
            "detail_company": organization.get("name", ""),
        }
        evidence = job.evidence
        if posted:
            evidence = f"{evidence} | 猎聘详情页发布日期 {posted.isoformat()}".strip(" |")
        return replace(
            job,
            title=clean_space(posting.get("title") or job.title),
            company=clean_space(organization.get("name") or job.company) or job.company,
            city=clean_space(address.get("addressLocality") or address.get("streetAddress") or job.city)
            or job.city,
            salary=salary or job.salary,
            experience=clean_space(posting.get("experienceRequirements") or job.experience)
            or job.experience,
            education=clean_space(posting.get("educationRequirements") or job.education)
            or job.education,
            posted_date=posted or job.posted_date,
            date_text=str(posting.get("datePosted") or job.date_text),
            date_basis="猎聘详情页发布日期（JSON-LD datePosted）"
            if posted
            else job.date_basis,
            evidence=evidence,
            extra=extra,
        )

    def enrich(self, jobs: list[Job]) -> list[Job]:
        """原地替换可补全的猎聘候选；失败时保留 360 摘要数据继续跑。"""
        out = list(jobs)
        for index, job in enumerate(jobs):
            host = urlparse(job.url).netloc.lower()
            if job.source != "猎聘" or "liepin.com" not in host:
                continue
            if not LIEPIN_DETAIL_RE.search(job.url):
                continue
            html = self._fetch(job.url)
            if not html:
                if self.blocked:
                    break
                continue
            updated = self.parse_detail(html, job)
            if "detail_source" in updated.extra:
                self.enriched_count += 1
            out[index] = updated
            if index < len(jobs) - 1 and self.delay:
                time.sleep(self.delay + random.random() * 0.3)
        # 调用方列表需要看到替换后的对象，原地回写。
        jobs[:] = out
        return jobs
