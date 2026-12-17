"""
统一的 LLM 客户端：本地 GGUF 后端（默认） + OpenAI 兼容后端（备选）。

设计原则（沿用课程 llm_client.py 的约定，只把「模型从哪来」换成可调开关）：
  1. chat(messages, tools=None, temperature=0.0) 的签名与返回形状完全不变，
     返回 (message, usage)。message 必须长得像 OpenAI 的 message 对象：
       - message.content: str
       - message.tool_calls: list[tc]，每个 tc.id / tc.function.name /
         tc.function.arguments 都要有。
     llama.cpp 原生返回的是 dict，这里用 SimpleNamespace 做形状适配，
     因此 harness/react.py、三种 Provider、评测脚本一行都不用改。
  2. 本地后端不依赖网络、不需要 API Key；OpenAI 后端走环境变量，
     与课程原文件兼容（换服务商不改代码）。
  3. 模型只加载一次（lru_cache），agent 多轮调用复用同一份 KV cache 上下文。

环境变量：
  LLM_BACKEND        local（默认）| openai
  LLM_LOCAL_GGUF     本地 GGUF 路径（默认值指向已下载的 Qwen2.5-3B）
  LLM_N_GPU_LAYERS   GPU 卸载层数，-1 表示全部（默认 -1）；0 表示纯 CPU
  LLM_N_CTX          上下文窗口（默认 8192）
  LLM_MAX_TOKENS     单次生成上限（默认 1024）
  LLM_VERBOSE        1 打开 llama.cpp 日志
  ---- 以下仅 openai 后端使用 ----
  LLM_API_KEY / DEEPSEEK_API_KEY   必填
  LLM_BASE_URL       默认 https://api.deepseek.com
  LLM_MODEL          默认 deepseek-v4-flash
  LLM_EXTRA_HEADERS  JSON 字符串
  LLM_DISABLE_THINKING  1 时关闭推理模型的思考模式
"""

import json
import os
from functools import lru_cache
from types import SimpleNamespace

DEFAULT_GGUF = (
    r"F:\huggingface_cache\models\Qwen2.5-3B-Instruct-GGUF"
    r"\qwen2.5-3b-instruct-q4_k_m.gguf"
)


class LLMConfigError(RuntimeError):
    """启动时就暴露配置问题，不要在十几层调用栈之后才炸。"""


def _env_flag(name: str) -> bool:
    return os.getenv(name, "").strip().lower() in {"1", "true", "yes", "on"}


def _backend() -> str:
    return (os.getenv("LLM_BACKEND", "local") or "local").strip().lower()


def _to_obj(value):
    """dict/list -> SimpleNamespace，把 llama.cpp 的返回掰成 OpenAI 消息形状。"""
    if isinstance(value, dict):
        return SimpleNamespace(**{k: _to_obj(v) for k, v in value.items()})
    if isinstance(value, list):
        return [_to_obj(x) for x in value]
    return value


# ------------------------------------------------------------------ 本地后端
@lru_cache(maxsize=1)
def _get_local_llm():
    try:
        from llama_cpp import Llama
    except ImportError as e:
        raise LLMConfigError(
            "本地后端需要 llama-cpp-python：pip install llama-cpp-python"
        ) from e

    gguf = os.getenv("LLM_LOCAL_GGUF", DEFAULT_GGUF)
    if not os.path.isfile(gguf):
        raise LLMConfigError(f"找不到本地模型文件：{gguf}（可设置 LLM_LOCAL_GGUF）")

    n_gpu = int(os.getenv("LLM_N_GPU_LAYERS", "-1"))
    n_ctx = int(os.getenv("LLM_N_CTX", "8192"))
    # 注意：当前显存被 Wallpaper Engine / NVIDIA Broadcast 等后台占用约 3G，
    # 3B Q4_K_M 约 2G，全部 offload 仍安全；若显存吃紧改 LLM_N_GPU_LAYERS=20。
    return Llama(
        model_path=gguf,
        n_ctx=n_ctx,
        n_gpu_layers=n_gpu,
        verbose=_env_flag("LLM_VERBOSE"),
        # 关闭 llama.cpp 自带的并发锁噪声音；单进程 agent 用不到多线程批处理
        use_mmap=True,
    )


def _loads_loose(text):
    """
    宽容解析工具调用 JSON（搜索式修复）。

    为什么不能只写 json.loads，甚至不能只「剥一层」（实测踩过三次，别简化）：
      Qwen2.5 GGUF 经 llama.cpp 渲染工具模板时，Jinja 的 {{ }} 转义会残留，
      而且同一条命令多次运行，残留位置和层数都不一样。实测见过：
        A) {{"name": "x", "arguments": {"symbol": "600519"}}}   仅开头多一个 {
        B) {{"name": "x", "arguments": {{"symbol": "茅台"}}}}    内外都是双括号
      「统一折叠 {{ }}」能救 B，但会把 A 结尾 arguments 的 } 一起吃掉；
      「剥首尾各一」能救部分 A，救不了 B。所以这里不做单一假设，而是
      对候选字符串做广度优先搜索：每步允许「删开头 {」「删结尾 }」「折叠 {{ }}」，
      深度上限 3。候选最多几十个，开销可忽略，覆盖所有已知变体。
    """
    if not isinstance(text, str):
        return None
    t = text.strip()
    if not t:
        return None

    from collections import deque

    seen = {t}
    queue = deque([(t, 0)])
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
        for cand in candidates:
            if cand and cand not in seen:
                seen.add(cand)
                queue.append((cand, depth + 1))
    return None


def _tool_calls_from_text(content: str, tools: list[dict]) -> list:
    """
    兜底：从模型文本里还原 OpenAI 形状的 tool_calls。

    为什么需要这一层（实测结论，别删）：
      Qwen2.5-3B-Instruct 官方 GGUF 配 llama.cpp 0.3.38，传 tools=[...] 后
      模型确实输出了正确的工具名与参数，但包在 <tool_call>...</tool_call> 文本里，
      llama.cpp 的 message.tool_calls 是空的。若不兜底，课程 harness 会把
      "我决定调用工具" 这段话当成最终答案，整套 agent 退化成普通问答。

    这是课程第 9 讲「手写 Prompt 解析版 vs 原生 tool_calls」的现实版：
    这里两者并存 —— 原生字段优先，文本解析兜底，harness 完全无感。
    """
    import re

    if not content:
        return []
    calls = []

    # 格式 A：<tool_call>{{"name": "xxx", "arguments": {...}}}</tool_call>
    for block in re.findall(r"<tool_call>(.*?)</tool_call>", content, flags=re.S):
        obj = _loads_loose(block)
        if isinstance(obj, dict) and obj.get("name"):
            args = obj.get("arguments", {})
            if isinstance(args, str):
                args = _loads_loose(args) or {}
            calls.append((str(obj["name"]), args if isinstance(args, dict) else {}))

    # 格式 B：<function=xxx><parameter=key>value</parameter></function>
    # （三值量化版 Bonsai-27B 用这种；保留解析只为兼容旧模型，不建议日常用）
    if not calls:
        for m in re.finditer(r"<function=([^>]+)>(.*?)</function>", content, flags=re.S):
            name = m.group(1).strip()
            args = {}
            for pm in re.finditer(r"<parameter=([^>]+)>(.*?)</parameter>", m.group(2), flags=re.S):
                args[pm.group(1).strip()] = pm.group(2).strip()
            if name:
                calls.append((name, args))

    # 格式 C：裸 JSON（无标签），仅在模型明确只输出一个对象时尝试
    if not calls and content.strip().startswith("{"):
        obj = _loads_loose(content)
        if isinstance(obj, dict) and obj.get("name"):
            args = obj.get("arguments", {})
            if isinstance(args, str):
                args = _loads_loose(args) or {}
            calls.append((str(obj["name"]), args if isinstance(args, dict) else {}))

    known = {s["function"]["name"] for s in (tools or [])}
    out = []
    for i, (name, args) in enumerate(calls):
        if name not in known:
            # 幻觉工具名也照常回填，让工具层返回「没有这个工具」，
            # 模型看到错误后能自我纠正 —— 这正是 L3 失败恢复要测的行为。
            pass
        out.append(SimpleNamespace(
            id=f"call_local_{i}",
            type="function",
            function=SimpleNamespace(
                name=name,
                arguments=json.dumps(args, ensure_ascii=False),
            ),
        ))
    return out


def _chat_local(messages, tools, temperature):
    llm = _get_local_llm()
    kwargs = {
        "messages": messages,
        "temperature": temperature,
        "max_tokens": int(os.getenv("LLM_MAX_TOKENS", "768")),
        # 3B 在长回答时容易复读（实测把同一平台重复列了 9 遍、撞到 1024 上限，耗时 90 秒）。
        # 加一点重复惩罚抑制复读；配合提示词「最多 6 条、不要重复」。
        "repeat_penalty": float(os.getenv("LLM_REPEAT_PENALTY", "1.15")),
        "frequency_penalty": float(os.getenv("LLM_FREQUENCY_PENALTY", "0.2")),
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
            # 静默退化最难查：模型明明想调工具，harness 却把这段文本当最终答案。
            # 这里只在 stderr 提醒（不污染 --json 的 stdout），并把原文留给排查。
            import sys
            print("[llm_client][警告] 模型输出了 <tool_call> 但解析失败，"
                  "本次将按普通回答处理。原文前 200 字：\n"
                  f"{content[:200]}", file=sys.stderr)
    usage = {
        "prompt": (resp.get("usage") or {}).get("prompt_tokens", 0) or 0,
        "completion": (resp.get("usage") or {}).get("completion_tokens", 0) or 0,
    }
    return msg, usage


# ------------------------------------------------------------- OpenAI 后端
@lru_cache(maxsize=1)
def get_client():
    """预检用：本地后端在首次 chat 时加载模型，这里只校验路径存在。"""
    if _backend() == "local":
        gguf = os.getenv("LLM_LOCAL_GGUF", DEFAULT_GGUF)
        if not os.path.isfile(gguf):
            raise LLMConfigError(f"找不到本地模型文件：{gguf}")
        return SimpleNamespace(backend="local", gguf=gguf)

    api_key = os.getenv("LLM_API_KEY") or os.getenv("DEEPSEEK_API_KEY")
    if not api_key:
        raise LLMConfigError(
            "未配置 API Key。请设置 LLM_API_KEY（或 DEEPSEEK_API_KEY）环境变量后重试。"
        )
    from openai import OpenAI

    base_url = os.getenv("LLM_BASE_URL", "https://api.deepseek.com")
    extra_headers = {}
    raw_headers = os.getenv("LLM_EXTRA_HEADERS", "").strip()
    if raw_headers:
        try:
            extra_headers = json.loads(raw_headers)
        except json.JSONDecodeError as e:
            raise LLMConfigError(f"LLM_EXTRA_HEADERS 不是合法 JSON: {e}") from e
    return OpenAI(api_key=api_key, base_url=base_url,
                  default_headers=extra_headers or None)


def get_model() -> str:
    return os.getenv("LLM_MODEL", "deepseek-v4-flash")


def build_extra_body() -> dict:
    if not _env_flag("LLM_DISABLE_THINKING"):
        return {}
    return {"chat_template_kwargs": {"enable_thinking": False}}


def _chat_openai(messages, tools, temperature):
    client = get_client()
    kwargs = {
        "model": get_model(),
        "messages": messages,
        "temperature": temperature,
    }
    if tools:
        kwargs["tools"] = tools
        kwargs["tool_choice"] = "auto"
    extra_body = build_extra_body()
    if extra_body:
        kwargs["extra_body"] = extra_body
    resp = client.chat.completions.create(**kwargs)
    usage = {
        "prompt": getattr(resp.usage, "prompt_tokens", 0) or 0,
        "completion": getattr(resp.usage, "completion_tokens", 0) or 0,
    }
    return resp.choices[0].message, usage


# ------------------------------------------------------------------ 统一入口
def chat(messages: list[dict], tools: list[dict] | None = None,
         temperature: float = 0.0):
    """
    单次对话调用，返回 (message, usage)。

    temperature 默认 0：与课程一致，让同一个问题得到可复现的轨迹。
    本地 3B 模型在 temperature=0 下工具选择更稳定、更少漂移。
    """
    if _backend() == "local":
        return _chat_local(messages, tools, temperature)
    return _chat_openai(messages, tools, temperature)
