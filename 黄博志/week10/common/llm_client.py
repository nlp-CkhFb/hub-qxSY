"""One small LLM client with two authentication modes.

The DeepSeek Harness account is not a public API key.  Its grant token is sent
as ``x-dsh-auth-token``; ordinary DeepSeek/OpenAI keys use ``Authorization:
Bearer``.  Both hit the same OpenAI-compatible chat-completions endpoint.

This is reused by the Web RAG project so the same current API can do two jobs:
query planning (small JSON) and answer generation (grounded, cited text).
"""

from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from openai import APIConnectionError, APIError, APITimeoutError, OpenAI, RateLimitError

DEFAULT_BASE_URL = "https://api.deepseek.com"
DEFAULT_MODEL = "deepseek-flash"
_TOKEN_RE = re.compile(r"(?m)^\s*token:\s*[\"']?([A-Za-z0-9._~+/=-]{20,})")


class LLMConfigError(RuntimeError):
    """No usable credential was found."""


class LLMError(RuntimeError):
    """The model call failed after retries."""


@dataclass
class ChatResult:
    content: str = ""
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    finish_reason: str = "stop"
    usage: dict[str, int] = field(default_factory=dict)
    raw: Any = None


def load_dsh_token(path: str | Path | None = None) -> str:
    """Read the grant token from the DSH credential file without logging it."""
    if path is None:
        home = os.getenv("DSH_HOME") or str(Path.home() / ".dsh")
        path = Path(home) / ".credentials.yaml"
    path = Path(path)
    if not path.exists():
        raise LLMConfigError(
            f"没有找到 DSH 凭据文件 {path}；请设置 DSH_AUTH_TOKEN，或先登录 DeepSeek Harness。"
        )
    text = path.read_text(encoding="utf-8", errors="replace")
    tokens = _TOKEN_RE.findall(text)
    if not tokens:
        raise LLMConfigError(
            f"DSH 凭据文件 {path} 中没有 token 字段；请设置 DSH_AUTH_TOKEN。"
        )
    return tokens[0]


class LLMClient:
    def __init__(
        self,
        *,
        model: str = DEFAULT_MODEL,
        api_key: str | None = None,
        dsh_token: str | None = None,
        base_url: str | None = None,
        timeout: float = 90.0,
        max_tokens: int = 2048,
        temperature: float = 0.2,
    ) -> None:
        headers: dict[str, str] = {}
        if dsh_token:
            api_key = "dsh-account"
            headers["x-dsh-auth-token"] = dsh_token
        if not api_key:
            raise LLMConfigError("缺少 API key 或 DSH token")

        self.model = model
        self.base_url = base_url or DEFAULT_BASE_URL
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.auth_mode = "dsh_account" if dsh_token else "api_key"
        self._client = OpenAI(
            api_key=api_key,
            base_url=self.base_url,
            default_headers=headers or None,
            timeout=timeout,
            max_retries=0,
        )

    @classmethod
    def from_env(
        cls,
        *,
        model: str | None = None,
        base_url: str | None = None,
        dsh_account: bool = False,
        **kwargs: Any,
    ) -> "LLMClient":
        model = model or os.getenv("LLM_MODEL") or DEFAULT_MODEL
        base_url = base_url or os.getenv("LLM_BASE_URL") or DEFAULT_BASE_URL

        api_key = (
            os.getenv("LLM_API_KEY")
            or os.getenv("DEEPSEEK_API_KEY")
            or os.getenv("OPENAI_API_KEY")
        )
        if api_key:
            return cls(model=model, api_key=api_key, base_url=base_url, **kwargs)

        token = os.getenv("DSH_AUTH_TOKEN")
        if not token and (dsh_account or os.getenv("DSH_ACCOUNT", "").lower() in {"1", "true", "yes"}):
            token = load_dsh_token()
        if token:
            return cls(model=model, dsh_token=token, base_url=base_url, **kwargs)

        raise LLMConfigError(
            "未找到模型凭据。三种方式任选其一：\n"
            "  1. 设置 LLM_API_KEY（普通 DeepSeek/OpenAI key）；\n"
            "  2. 设置 DSH_AUTH_TOKEN（DSH 账号 grant token）；\n"
            "  3. 加 --dsh-account，自动读取 ~/.dsh/.credentials.yaml。"
        )

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        *,
        tool_choice: str = "auto",
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> ChatResult:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature if temperature is None else temperature,
            "max_tokens": self.max_tokens if max_tokens is None else max_tokens,
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = tool_choice

        last_error: Exception | None = None
        for attempt in range(3):
            try:
                response = self._client.chat.completions.create(**kwargs)
                break
            except (APIConnectionError, APITimeoutError) as exc:
                last_error = exc
                if attempt == 2:
                    raise LLMError(f"连接模型服务失败：{exc}") from exc
                time.sleep(1.0 * (attempt + 1))
            except RateLimitError as exc:
                last_error = exc
                if attempt == 2:
                    raise LLMError(f"模型服务限流：{exc}") from exc
                time.sleep(2.0 * (attempt + 1))
            except APIError as exc:
                raise LLMError(f"模型服务返回错误：{exc}") from exc
        else:  # pragma: no cover - the loop either breaks or raises
            raise LLMError(f"模型调用失败：{last_error}")

        choice = response.choices[0]
        message = choice.message
        tool_calls: list[dict[str, Any]] = []
        for call in message.tool_calls or []:
            tool_calls.append(
                {
                    "id": call.id,
                    "type": "function",
                    "function": {
                        "name": call.function.name,
                        "arguments": call.function.arguments or "",
                    },
                }
            )

        usage_obj = getattr(response, "usage", None)
        usage = {
            "prompt": int(getattr(usage_obj, "prompt_tokens", 0) or 0),
            "completion": int(getattr(usage_obj, "completion_tokens", 0) or 0),
            "total": int(getattr(usage_obj, "total_tokens", 0) or 0),
            "cached": int(
                getattr(getattr(usage_obj, "prompt_tokens_details", None), "cached_tokens", 0) or 0
            ),
        }
        return ChatResult(
            content=message.content or "",
            tool_calls=tool_calls,
            finish_reason=choice.finish_reason or "stop",
            usage=usage,
            raw=response,
        )
