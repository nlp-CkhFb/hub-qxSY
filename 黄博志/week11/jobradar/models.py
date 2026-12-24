"""岗位数据模型：所有采集源最终都归一化到这个结构。"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from datetime import date, datetime
from typing import Any


@dataclass
class Job:
    title: str
    company: str = "未披露"
    city: str = "杭州"
    salary: str = ""
    experience: str = ""
    education: str = ""
    posted_date: date | None = None
    date_text: str = ""
    date_basis: str = "搜索索引日期"
    source: str = ""
    url: str = ""
    evidence: str = ""
    search_query: str = ""
    collected_at: datetime | None = None
    source_site: str = ""
    raw_title: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        data = asdict(self)
        if self.posted_date:
            data["posted_date"] = self.posted_date.isoformat()
        if self.collected_at:
            data["collected_at"] = self.collected_at.isoformat(timespec="seconds")
        return data

    @classmethod
    def from_dict(cls, data: dict) -> "Job":
        allowed = {item.name for item in fields(cls)}
        payload = {key: value for key, value in data.items() if key in allowed}
        if isinstance(payload.get("posted_date"), str) and payload["posted_date"]:
            payload["posted_date"] = date.fromisoformat(payload["posted_date"])
        if isinstance(payload.get("collected_at"), str) and payload["collected_at"]:
            payload["collected_at"] = datetime.fromisoformat(payload["collected_at"])
        return cls(**payload)
