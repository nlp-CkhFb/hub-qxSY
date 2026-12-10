"""Recorded network responses for deterministic tests and offline demos.

Live tools are still the default.  ``TOOLS_MOCK=1`` switches network tools to
this store; local tools always execute for real.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from common.types import ToolResult
from . import messages

_FIXTURES_PATH = Path(__file__).with_name("fixtures.json")
_cache: dict[str, list[dict[str, Any]]] | None = None


def enabled() -> bool:
    return os.getenv("TOOLS_MOCK", "").strip().lower() in {"1", "true", "yes", "on"}


def reset_cache() -> None:
    global _cache
    _cache = None


def _load() -> dict[str, list[dict[str, Any]]]:
    global _cache
    if _cache is None:
        if not _FIXTURES_PATH.exists():
            _cache = {}
        else:
            with _FIXTURES_PATH.open("r", encoding="utf-8") as handle:
                _cache = json.load(handle)
    return _cache


def _matches(match: dict[str, Any], args: dict[str, Any]) -> bool:
    for key, expected in match.items():
        actual = args.get(key)
        if actual is None:
            return False
        if str(actual).strip().lower() != str(expected).strip().lower():
            return False
    return True


def lookup(tool: str, args: dict[str, Any]) -> ToolResult | None:
    """Return the best recorded response, or None when nothing matches."""
    if not enabled():
        return None
    candidates = _load().get(tool, [])
    best: dict[str, Any] | None = None
    best_score = -1
    for item in candidates:
        match = item.get("match") or {}
        if _matches(match, args) and len(match) > best_score:
            best = item
            best_score = len(match)
    if best is None:
        return None

    payload = best.get("result") or {}
    ok = bool(payload.get("ok", True))
    content = str(payload.get("content", ""))
    if ok:
        result = ToolResult.success(
            content,
            data=payload.get("data"),
            latency_ms=int(payload.get("latency_ms", 0)),
            meta={"mock": True},
        )
    else:
        result = ToolResult.failure(
            content,
            str(payload.get("error_type", "exec_error")),
            data=payload.get("data"),
            latency_ms=int(payload.get("latency_ms", 0)),
            meta={"mock": True},
        )
    return result


def forced_error(tool: str, args: dict[str, Any]) -> ToolResult | None:
    """Read ``TOOLS_FORCE_ERROR`` and inject a failure for matching calls."""
    raw = os.getenv("TOOLS_FORCE_ERROR", "").strip()
    if not raw:
        return None
    try:
        spec = json.loads(raw)
    except ValueError:
        return None
    if not isinstance(spec, dict) or spec.get("tool") != tool:
        return None
    if not _matches(spec.get("match_args") or {}, args):
        return None
    kind = str(spec.get("kind", "exec_error"))
    if kind not in {"empty", "timeout", "exec_error", "invalid_args"}:
        kind = "exec_error"
    reason = str(spec.get("reason") or f"已注入 {kind} 故障")
    content = messages.fail_block(
        "故障注入",
        reason,
        next_steps=["这是测试用的失败注入；真实运行请取消 TOOLS_FORCE_ERROR"],
    )
    return ToolResult.failure(content, kind, meta={"mock": True, "forced": True})
