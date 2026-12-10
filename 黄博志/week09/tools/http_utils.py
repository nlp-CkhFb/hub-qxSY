"""One HTTP entry point so every network tool fails in the same vocabulary."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import requests

DEFAULT_TIMEOUT = 10.0
USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
)

_session: requests.Session | None = None


def _get_session() -> requests.Session:
    global _session
    if _session is None:
        _session = requests.Session()
        _session.headers.update({"User-Agent": USER_AGENT})
    return _session


def reset_session() -> None:
    """Drop the connection pool after a connection-level failure.

    A stale pooled connection can make every later request fail the same way;
    recreating the session is the cheap fix used by the reference project.
    """
    global _session
    if _session is not None:
        try:
            _session.close()
        except Exception:
            pass
    _session = None


@dataclass
class HttpResult:
    ok: bool
    data: Any = None
    error_type: str | None = None
    error: str = ""
    status: int | None = None
    latency_ms: int = 0
    url: str = ""

    def as_failure(self, fallback: str = "请求失败") -> "HttpResult":
        if self.ok:
            return self
        if not self.error:
            self.error = fallback
        return self


def request(
    url: str,
    *,
    params: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = DEFAULT_TIMEOUT,
    encoding: str | None = None,
    as_json: bool = False,
    retries: int = 1,
) -> HttpResult:
    """GET a URL and classify the outcome as ok / empty / timeout / exec_error."""
    started = time.perf_counter()
    response: requests.Response | None = None
    last_error = ""

    for attempt in range(retries + 1):
        try:
            response = _get_session().get(url, params=params, headers=headers, timeout=timeout)
            break
        except requests.Timeout as exc:
            return HttpResult(
                False,
                error_type="timeout",
                error=f"请求超时（{timeout:g}s）：{exc}",
                latency_ms=int((time.perf_counter() - started) * 1000),
                url=url,
            )
        except requests.ConnectionError as exc:
            last_error = str(exc)
            if attempt < retries:
                reset_session()
                time.sleep(0.2)
                continue
            return HttpResult(
                False,
                error_type="exec_error",
                error=f"连接失败：{last_error}",
                latency_ms=int((time.perf_counter() - started) * 1000),
                url=url,
            )
        except requests.RequestException as exc:
            return HttpResult(
                False,
                error_type="exec_error",
                error=f"请求失败：{exc}",
                latency_ms=int((time.perf_counter() - started) * 1000),
                url=url,
            )

    elapsed = int((time.perf_counter() - started) * 1000)
    if response is None:
        return HttpResult(False, error_type="exec_error", error=last_error or "无响应", latency_ms=elapsed, url=url)

    if response.status_code >= 400:
        return HttpResult(
            False,
            error_type="exec_error",
            error=f"HTTP {response.status_code}",
            status=response.status_code,
            latency_ms=elapsed,
            url=url,
        )

    if encoding:
        response.encoding = encoding
    text = response.text
    if not text or not text.strip():
        return HttpResult(
            False,
            error_type="empty",
            error="接口返回空内容",
            status=response.status_code,
            latency_ms=elapsed,
            url=url,
        )

    if as_json:
        try:
            data = response.json()
        except ValueError as exc:
            return HttpResult(
                False,
                error_type="exec_error",
                error=f"返回内容不是合法 JSON：{exc}",
                status=response.status_code,
                latency_ms=elapsed,
                url=url,
            )
        return HttpResult(True, data=data, status=response.status_code, latency_ms=elapsed, url=url)

    return HttpResult(True, data=text, status=response.status_code, latency_ms=elapsed, url=url)
