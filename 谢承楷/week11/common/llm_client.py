"""
统一 LLM 客户端：支持本地 GGUF（llama-cpp-python）与 OpenAI 兼容接口切换。

核心设计：
1. 自动从项目根目录 `.env` 读取配置，避免源码写死本机路径或密钥；
2. 返回形状严格对齐 OpenAI SDK 的 `(message, usage)`，使 ReAct Harness 对后端无感；
3. 针对本地小参数模型（如 Qwen2.5-3B-Instruct-GGUF）内置三层工具调用恢复：
   - 原生 `message.tool_calls` 优先；
   - 解析 `<tool_call>...</tool_call>` 与 `<function=...>...</function>`；
   - 深度为 3 的 BFS `_loads_loose` 修复 Jinja 模板残留的多余 `{{ }}` 括号。
"""

from __future__ import annotations

import json
import os
import re
import sys
from collections import deque
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace


class LLMConfigError(RuntimeError):
    """配置或模型文件缺失异常。"""


def _load_dotenv() -> None:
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


_load_dotenv()


def _env_flag(name: str) -> bool:
    return os.getenv(name, "").strip().lower() in {"1", "true", "yes", "on"}


def _backend() -> str:
    return (os.getenv("LLM_BACKEND", "local") or "local").strip().lower()


def _discover_default_gguf() -> str:
    """按环境变量 -> 常见缓存位置顺序发现本地 GGUF 模型，避免源码硬编码个人目录。"""
    configured = os.getenv("LLM_LOCAL_GGUF", "").strip()
    if configured:
        return configured

    candidates: list[Path] = []
    hf_home = os.getenv("HF_HOME", "").strip()
    if hf_home:
        candidates.append(Path(hf_home) / "models" / "Qwen2.5-3B-Instruct-GGUF" / "qwen2.5-3b-instruct-q4_k_m.gguf")
    models_dir = os.getenv("LOCAL_MODELS_DIR", "").strip()
    if models_dir:
        candidates.append(Path(models_dir) / "Qwen2.5-3B-Instruct-GGUF" / "qwen2.5-3b-instruct-q4_k_m.gguf")
    candidates.append(Path.home() / ".cache" / "huggingface" / "models" / "Qwen2.5-3B-Instruct-GGUF" / "qwen2.5-3b-instruct-q4_k_m.gguf")

    for p in candidates:
        if p.is_file():
            return str(p)
    return ""


def _to_obj(value):
    """递归把 dict/list 转成 SimpleNamespace，对齐 OpenAI message 对象属性访问。"""
    if isinstance(value, dict):
        return SimpleNamespace(**{k: _to_obj(v) for k, v in value.items()})
    if isinstance(value, list):
        return [_to_obj(x) for x in value]
    return value


def _repair_kv_typos(text: str) -> str:
    """
    修复小模型受 repeat_penalty 影响产生的典型键名冒号/缺左引号畸形。
    例如：`{"name: ": project_resume_audit"}` -> `{"name": "project_resume_audit"}`
    """
    # 1. 处理 `"key: ": bare_value"` -> `"key": "bare_value"`
    fixed = re.sub(
        r'"([A-Za-z0-9_]+)\s*:\s*"\s*:\s*([^"{}\[\],\n]+)"',
        lambda m: f'"{m.group(1)}": "{m.group(2).strip()}"',
        text,
    )
    # 2. 处理 `"key": bare_value"`（缺少右值左引号）
    fixed = re.sub(
        r'"([A-Za-z0-9_]+)"\s*:\s*([A-Za-z_][A-Za-z0-9_./:-]*)"',
        r'"\1": "\2"',
        fixed,
    )
    return fixed


def _loads_loose(text: str) -> dict | None:
    """
    宽容解析工具调用 JSON（BFS 搜索式括号修复 + 常见引号畸形修复，深度上限 3）。

    Qwen2.5 GGUF 在 llama.cpp 渲染 tool template 时可能残留 `{{` / `}}` 或首尾多余花括号，
    单一规则无法同时救所有变体，通过有界 BFS（剥首 `{`、剥尾 `}`、折叠 `{{}}`）安全恢复。
    """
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
    """从单个块中提取一个或多个 JSON 对象（兼容块内用逗号或换行并列多个 tool_call）。"""
    single = _loads_loose(block)
    if isinstance(single, dict):
        return [single]

    # 回退：用 raw_decode 扫描逗号/换行分隔的多个对象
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


def _tool_calls_from_text(content: str, tools: list[dict] | None = None) -> list:
    """从模型文本响应中提取并标准化工具调用为 OpenAI `tool_calls` 对象列表。"""
    if not content:
        return []
    calls: list[tuple[str, dict]] = []

    # 格式 A：<tool_call>{...}</tool_call>（支持单块内放多个对象）
    for block in re.findall(r"<tool_call>(.*?)</tool_call>", content, flags=re.S):
        for obj in _extract_json_objects(block):
            if obj.get("name"):
                args = obj.get("arguments", {})
                if isinstance(args, str):
                    args = _loads_loose(args) or {}
                calls.append((str(obj["name"]), args if isinstance(args, dict) else {}))

    # 格式 B：<function=xxx><parameter=k>v</parameter></function>
    if not calls:
        for m in re.finditer(r"<function=([^>]+)>(.*?)</function>", content, flags=re.S):
            name = m.group(1).strip()
            args = {}
            for pm in re.finditer(r"<parameter=([^>]+)>(.*?)</parameter>", m.group(2), flags=re.S):
                args[pm.group(1).strip()] = pm.group(2).strip()
            if name:
                calls.append((name, args))

    # 格式 C：仅输出单个裸 JSON 对象
    if not calls and content.strip().startswith("{"):
        obj = _loads_loose(content)
        if isinstance(obj, dict) and obj.get("name"):
            args = obj.get("arguments", {})
            if isinstance(args, str):
                args = _loads_loose(args) or {}
            calls.append((str(obj["name"]), args if isinstance(args, dict) else {}))

    out = []
    for i, (name, args) in enumerate(calls):
        out.append(SimpleNamespace(
            id=f"call_local_{i}",
            type="function",
            function=SimpleNamespace(
                name=name,
                arguments=json.dumps(args, ensure_ascii=False),
            ),
        ))
    return out


@lru_cache(maxsize=1)
def _get_local_llm():
    try:
        from llama_cpp import Llama
    except ImportError as e:
        raise LLMConfigError("本地后端需要安装 llama-cpp-python") from e

    gguf = _discover_default_gguf()
    if not gguf or not os.path.isfile(gguf):
        raise LLMConfigError(
            "未找到本地 GGUF 模型文件。请在 .env 中设置 LLM_LOCAL_GGUF=/path/to/model.gguf"
        )

    n_gpu = int(os.getenv("LLM_N_GPU_LAYERS", "-1"))
    n_ctx = int(os.getenv("LLM_N_CTX", "8192"))
    return Llama(
        model_path=gguf,
        n_ctx=n_ctx,
        n_gpu_layers=n_gpu,
        verbose=_env_flag("LLM_VERBOSE"),
        use_mmap=True,
    )


def _chat_local(messages: list[dict], tools: list[dict] | None, temperature: float):
    llm = _get_local_llm()
    kwargs = {
        "messages": messages,
        "temperature": temperature,
        "max_tokens": int(os.getenv("LLM_MAX_TOKENS", "900")),
        "repeat_penalty": float(os.getenv("LLM_REPEAT_PENALTY", "1.15")),
        "frequency_penalty": float(os.getenv("LLM_FREQUENCY_PENALTY", "0.2")),
        "stop": ["<tool_response>", "\nuser\n<tool_response>"],
    }
    if tools:
        kwargs["tools"] = tools
        kwargs["tool_choice"] = "auto"

    resp = llm.create_chat_completion(**kwargs)
    msg = _to_obj(resp["choices"][0]["message"])
    if tools and not (getattr(msg, "tool_calls", None) or []):
        content = getattr(msg, "content", "") or ""
        recovered = _tool_calls_from_text(content, tools)
        if recovered:
            msg.tool_calls = recovered
        elif "<tool_call" in content:
            print(
                f"[llm_client][警告] 检测到 <tool_call> 但解析失败，内容前 160 字：{content[:160]}",
                file=sys.stderr,
            )

    usage = {
        "prompt": (resp.get("usage") or {}).get("prompt_tokens", 0) or 0,
        "completion": (resp.get("usage") or {}).get("completion_tokens", 0) or 0,
    }
    return msg, usage


@lru_cache(maxsize=1)
def get_client():
    """校验当前后端配置并返回句柄或 OpenAI 客户端。"""
    if _backend() == "local":
        gguf = _discover_default_gguf()
        if not gguf or not os.path.isfile(gguf):
            raise LLMConfigError("本地模式未配置有效的 LLM_LOCAL_GGUF 路径")
        return SimpleNamespace(backend="local", gguf=gguf)

    api_key = os.getenv("LLM_API_KEY") or os.getenv("DEEPSEEK_API_KEY") or os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise LLMConfigError("OpenAI 模式需要配置 LLM_API_KEY 或 DEEPSEEK_API_KEY")
    from openai import OpenAI

    base_url = os.getenv("LLM_BASE_URL", "https://api.deepseek.com")
    return OpenAI(api_key=api_key, base_url=base_url)


def get_model() -> str:
    if _backend() == "local":
        gguf = _discover_default_gguf()
        return Path(gguf).name if gguf else "local-gguf"
    return os.getenv("LLM_MODEL", "deepseek-chat")


def chat(
    messages: list[dict],
    tools: list[dict] | None = None,
    temperature: float = 0.0,
):
    """统一对话入口：返回 `(message, {"prompt": int, "completion": int})`。"""
    if _backend() == "local":
        return _chat_local(messages, tools, temperature)

    client = get_client()
    kwargs = {
        "model": get_model(),
        "messages": messages,
        "temperature": temperature,
    }
    if tools:
        kwargs["tools"] = tools
        kwargs["tool_choice"] = "auto"
    resp = client.chat.completions.create(**kwargs)
    usage = {
        "prompt": getattr(resp.usage, "prompt_tokens", 0) or 0,
        "completion": getattr(resp.usage, "completion_tokens", 0) or 0,
    }
    return resp.choices[0].message, usage
