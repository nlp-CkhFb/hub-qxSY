"""
面向多槽位并发 llama-server 的 OpenAI 兼容客户端。

核心特性：
1. 线程安全并发调用：每次按环境变量配置创建/复用 httpx 连接池并发访问 `http://127.0.0.1:8081/v1`；
2. 保留针对本地 3B 模型（如 Qwen2.5-3B）的三层工具调用容错恢复：
   - 优先使用 server 返回的原生 `message.tool_calls`；
   - 兜底解析 `<tool_call>...</tool_call>` 文本块（支持单块多 JSON）；
   - 深度 3 BFS 括号修复 + 冒号引号错位修复（`_repair_kv_typos`），并加 `stop` 截断防 `<tool_response>` 幻觉；
3. 提供 `probe_server()` 查询 `llama-server` 的 `/health` 与 `/slots` 实时状态给 Web UI 展示。
"""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from collections import deque
from pathlib import Path
from types import SimpleNamespace


def load_dotenv() -> None:
    """用纯标准库加载项目根目录 .env（不覆盖已存在的环境变量）。"""
    env_path = Path(__file__).resolve().parent.parent / ".env"
    if not env_path.is_file():
        return
    for raw in env_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        key = k.strip()
        val = v.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = val


load_dotenv()


def _repair_kv_typos(text: str) -> str:
    fixed = re.sub(
        r'"([A-Za-z0-9_]+)\s*:\s*"\s*:\s*([^"{}\[\],\n]+)"',
        lambda m: f'"{m.group(1)}": "{m.group(2).strip()}"',
        text,
    )
    fixed = re.sub(
        r'"([A-Za-z0-9_]+)"\s*:\s*([A-Za-z_][A-Za-z0-9_./:-]*)"',
        r'"\1": "\2"',
        fixed,
    )
    return fixed


def _loads_loose(text: str) -> dict | None:
    """宽容解析工具调用 JSON（BFS 修复多余 `{{ }}` 或首尾多余括号，深度上限 3）。"""
    if not isinstance(text, str):
        return None
    t = text.strip()
    if not t:
        return None

    seeds = [t]
    repaired = _repair_kv_typos(t)
    if repaired != t:
        seeds.append(repaired)

    seen = set(seeds)
    queue = deque((s, 0) for s in seeds)
    while queue:
        s, depth = queue.popleft()
        if not s:
            continue
        try:
            obj = json.loads(s)
            if isinstance(obj, dict):
                return obj
        except (json.JSONDecodeError, TypeError):
            pass
        if depth >= 3:
            continue
        candidates = []
        if s.startswith("{"):
            candidates.append(s[1:])
        if s.endswith("}"):
            candidates.append(s[:-1])
        if "{{" in s or "}}" in s:
            candidates.append(s.replace("{{", "{").replace("}}", "}"))
        r = _repair_kv_typos(s)
        if r != s:
            candidates.append(r)
        for cand in candidates:
            if cand and cand not in seen:
                seen.add(cand)
                queue.append((cand, depth + 1))
    return None


def _extract_json_objects(block: str) -> list[dict]:
    single = _loads_loose(block)
    if isinstance(single, dict):
        return [single]

    decoder = json.JSONDecoder()
    objs: list[dict] = []
    idx, n = 0, len(block)
    while idx < n:
        while idx < n and block[idx] in " \t\r\n,":
            idx += 1
        if idx >= n or block[idx] != "{":
            idx += 1
            continue
        try:
            obj, end_idx = decoder.raw_decode(block, idx)
            if isinstance(obj, dict):
                objs.append(obj)
            idx = end_idx
        except json.JSONDecodeError:
            idx += 1
    return objs


def tool_calls_from_text(content: str, id_prefix: str = "call_rec") -> list:
    """当服务端未能填好 native `tool_calls` 时，从模型输出文本中抢救出工具调用。"""
    if not content:
        return []
    calls: list[tuple[str, dict]] = []

    for block in re.findall(r"<tool_call>(.*?)</tool_call>", content, flags=re.S):
        for obj in _extract_json_objects(block):
            if obj.get("name"):
                args = obj.get("arguments", {})
                if isinstance(args, str):
                    args = _loads_loose(args) or {}
                calls.append((str(obj["name"]), args if isinstance(args, dict) else {}))

    if not calls and content.strip().startswith("{"):
        for obj in _extract_json_objects(content):
            if obj.get("name"):
                args = obj.get("arguments", {})
                if isinstance(args, str):
                    args = _loads_loose(args) or {}
                calls.append((str(obj["name"]), args if isinstance(args, dict) else {}))

    out = []
    for i, (name, args) in enumerate(calls):
        out.append(SimpleNamespace(
            id=f"{id_prefix}_{i}",
            type="function",
            function=SimpleNamespace(
                name=name,
                arguments=json.dumps(args, ensure_ascii=False),
            ),
        ))
    return out


def get_base_url() -> str:
    return (os.getenv("LLM_BASE_URL", "http://127.0.0.1:8081/v1") or "").rstrip("/")


def get_model() -> str:
    return os.getenv("LLM_MODEL", "qwen2.5-3b-instruct-q4_k_m")


def _new_client():
    from openai import OpenAI

    api_key = os.getenv("LLM_API_KEY", "local-no-key-needed")
    return OpenAI(base_url=get_base_url(), api_key=api_key, timeout=90.0)


def probe_server() -> dict:
    """查询本地 llama-server 的 /health 与 /slots 实时并发槽位信息。"""
    base = get_base_url()
    root = base[:-3] if base.endswith("/v1") else base
    info = {
        "ok": False,
        "base_url": base,
        "model": get_model(),
        "slots_total": 0,
        "slots_busy": 0,
        "error": None,
    }
    try:
        with urllib.request.urlopen(f"{root}/health", timeout=2.0) as resp:
            body = json.loads(resp.read().decode("utf-8", errors="ignore") or "{}")
            info["ok"] = (resp.status == 200 and body.get("status", "ok") == "ok")
    except Exception as e:
        info["error"] = str(e)
        return info

    try:
        with urllib.request.urlopen(f"{root}/slots", timeout=2.0) as resp:
            slots = json.loads(resp.read().decode("utf-8", errors="ignore") or "[]")
            if isinstance(slots, list):
                info["slots_total"] = len(slots)
                info["slots_busy"] = sum(1 for s in slots if s.get("is_processing"))
    except Exception:
        pass
    return info


def chat(
    messages: list[dict],
    tools: list[dict] | None = None,
    temperature: float = 0.0,
    max_tokens: int = 800,
):
    """线程安全单次对话调用，返回 `(message, {"prompt": int, "completion": int})`。"""
    client = _new_client()
    kwargs: dict = {
        "model": get_model(),
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stop": ["<tool_response>", "\nuser\n<tool_response>"],
    }
    # 抑制 3B 小模型复读
    if "127.0.0.1" in get_base_url() or "localhost" in get_base_url():
        kwargs["extra_body"] = {"repeat_penalty": 1.15}
    if tools:
        kwargs["tools"] = tools
        kwargs["tool_choice"] = "auto"

    resp = client.chat.completions.create(**kwargs)
    msg = resp.choices[0].message
    if tools and not (getattr(msg, "tool_calls", None) or []):
        recovered = tool_calls_from_text(getattr(msg, "content", "") or "")
        if recovered:
            msg = SimpleNamespace(
                content=getattr(msg, "content", "") or "",
                tool_calls=recovered,
            )
    usage = {
        "prompt": getattr(resp.usage, "prompt_tokens", 0) or 0,
        "completion": getattr(resp.usage, "completion_tokens", 0) or 0,
    }
    return msg, usage
