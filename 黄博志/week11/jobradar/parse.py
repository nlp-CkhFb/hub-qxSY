"""标题、摘要、日期解析。

招聘站点的标题格式并不统一，这里只做能解释的规则，不追求“全解析”。
解析不到就留空，报告里会显示“未披露”，不猜。
"""

from __future__ import annotations

import re
from datetime import date, timedelta

DATE_RE = re.compile(
    r"(20\d{2})\s*[年\-/.]\s*(\d{1,2})\s*[月\-/.]\s*(\d{1,2})\s*日?"
)
SHORT_DATE_RE = re.compile(r"(?<!\d)(\d{1,2})\s*月\s*(\d{1,2})\s*日")
RELATIVE_RE = re.compile(r"(今天|今日|昨天|昨日|(\d{1,2})\s*天前|(\d{1,2})\s*小时前)")


def clean_space(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").replace("\u200b", "")).strip()


def parse_date(text: str, today: date | None = None) -> tuple[date | None, str]:
    """从摘要前缀提取日期；支持绝对日期和少量相对日期。"""
    today = today or date.today()
    text = clean_space(text)
    match = DATE_RE.search(text)
    if match:
        year, month, day = map(int, match.groups())
        try:
            return date(year, month, day), match.group(0)
        except ValueError:
            return None, match.group(0)
    match = SHORT_DATE_RE.search(text)
    if match:
        month, day = map(int, match.groups())
        try:
            parsed = date(today.year, month, day)
        except ValueError:
            return None, match.group(0)
        # 1 月初看到“12月28日”通常是去年；避免把跨年日期算到未来一年。
        if parsed > today + timedelta(days=1):
            try:
                parsed = date(today.year - 1, month, day)
            except ValueError:
                return None, match.group(0)
        return parsed, match.group(0)
    match = RELATIVE_RE.search(text)
    if match:
        token = match.group(0)
        if "今" in token:
            return today, token
        if "昨" in token:
            return today - timedelta(days=1), token
        if "小时" in token:
            return today, token
        days = int(re.search(r"(\d+)", token).group(1))
        return today - timedelta(days=days), token
    return None, ""


def parse_boss_title(raw: str) -> tuple[str, str]:
    raw = clean_space(raw)
    match = re.match(r"^[「【]\s*(.+?)\s*[」】]", raw)
    title = match.group(1) if match else raw
    title = re.sub(r"招聘$", "", title).strip()
    company = ""
    company_match = re.search(r"[」】]_?\s*(.+?)\s*招聘\s*[-_]\s*BOSS直聘", raw, re.I)
    if company_match:
        company = company_match.group(1).strip()
    if not company:
        company = "未披露"
    return title, company


def parse_liepin_title(raw: str) -> tuple[str, str]:
    raw = clean_space(raw)
    match = re.match(r"^【\s*(.*?)\s*】", raw)
    inner = match.group(1) if match else raw
    inner = re.sub(r"^杭州\s*[-\s]*", "", inner)
    inner = re.sub(r"^杭州\s*[-\s]*", "", inner)
    inner = re.sub(r"\s*招聘$", "", inner).strip()
    if inner.lower().startswith("杭州 ") and inner.count(" ") >= 1:
        inner = inner.split(" ", 1)[1].strip()
    company = "未披露"
    suffix = raw.split("】", 1)[1] if "】" in raw else ""
    company_match = re.match(r"^[-\s]*(.+?)\s*杭州招聘", suffix)
    if company_match:
        value = company_match.group(1).strip()
        company = "未披露（猎头职位）" if value in {"猎头顾问", "猎头"} else value
    return inner or raw, company


def parse_salary(text: str) -> str:
    match = re.search(
        r"(?:薪资|薪酬)\s*[:：]\s*([0-9][0-9.\-~—kKwW万千/月薪·xX]*)", text
    )
    return match.group(1).strip() if match else ""


def parse_experience(text: str) -> str:
    match = re.search(
        r"要求\s*[:：]\s*([0-9]+\s*[-–~]\s*[0-9]+\s*年|经验不限|应届|"
        r"[0-9]+\s*年以上)",
        text,
    )
    if match:
        return clean_space(match.group(1))
    match = re.search(r"(\d+\s*[-–~]\s*\d+\s*年|经验不限|应届生|应届)", text)
    return clean_space(match.group(1)) if match else ""


def parse_education(text: str) -> str:
    match = re.search(
        r"学历\s*[:：]\s*(本科|硕士|博士|大专|学历不限|中专|高中)", text
    )
    if match:
        return match.group(1)
    match = re.search(r"(本科|硕士|博士|大专|学历不限)", text)
    return match.group(1) if match else ""
