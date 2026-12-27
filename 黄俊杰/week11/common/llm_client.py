"""OpenAI 兼容 LLM 客户端 + 离线 mock。

课程 week11 的 react.py 只要求 common.llm_client.chat 返回:
    (message, usage)
message 需要有 .content 和 .tool_calls；tool_calls 的每项有 .id 和
.function.name / .function.arguments。

真实模型：设置 LLM_API_KEY（或 DEEPSEEK_API_KEY），可选 LLM_BASE_URL / LLM_MODEL。
离线演示：main.py 在 --backend mock（或 auto 且无 key）时调用 configure_mock()。
"""

import json
import os
from dataclasses import dataclass, field

import requests

MOCK = {"enabled": False, "target": "", "stage": 0}


class LLMConfigError(RuntimeError):
    pass


@dataclass
class Function:
    name: str
    arguments: str = "{}"


@dataclass
class ToolCall:
    id: str
    type: str = "function"
    function: Function = None

    def __post_init__(self):
        if self.function is None:
            self.function = Function("")


@dataclass
class Message:
    content: str = ""
    tool_calls: list = field(default_factory=list)


def configure_mock(target):
    MOCK.update(enabled=True, target=target, stage=0)


def reset_mock():
    MOCK.update(stage=0)


def has_key():
    return bool(os.getenv("LLM_API_KEY") or os.getenv("DEEPSEEK_API_KEY"))


def _post(payload):
    last = None
    for trust_env in (False, True):
        s = requests.Session()
        s.trust_env = trust_env
        s.proxies = {"http": None, "https": None} if not trust_env else {}
        try:
            r = s.post(f"{os.getenv('LLM_BASE_URL', 'https://api.deepseek.com').rstrip('/')}/chat/completions",
                       headers={"Authorization": f"Bearer {os.getenv('LLM_API_KEY') or os.getenv('DEEPSEEK_API_KEY')}"},
                       json=payload, timeout=120)
            if r.status_code < 400:
                return r.json()
            last = f"API {r.status_code}: {r.text[:300]}"
        except Exception as e:
            last = f"{type(e).__name__}: {e}"
    raise RuntimeError(last or "LLM 调用失败")


def chat(messages, tools=None, temperature=0.0, timeout=None):
    if MOCK["enabled"]:
        return _mock_chat(messages)

    if not has_key():
        raise LLMConfigError("未配置 LLM_API_KEY（或 DEEPSEEK_API_KEY）")
    payload = {"model": os.getenv("LLM_MODEL", "deepseek-chat"),
               "messages": messages, "temperature": temperature}
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"
    data = _post(payload)
    if not data.get("choices"):
        raise RuntimeError("模型返回异常：choices 为空")
    msg = data["choices"][0]["message"]
    calls = []
    for c in msg.get("tool_calls") or []:
        calls.append(ToolCall(c["id"], c.get("type", "function"),
                              Function(c["function"]["name"], c["function"].get("arguments", "{}"))))
    usage = data.get("usage") or {}
    return Message(msg.get("content") or "", calls), {
        "prompt": usage.get("prompt_tokens", 0),
        "completion": usage.get("completion_tokens", 0),
    }


def _mock_chat(messages):
    """离线演示：按 3 个工具依次执行，最后用观察结果拼自检输出。"""
    tool_msgs = [m.get("content", "") for m in messages if m.get("role") == "tool"]
    target = MOCK["target"]
    stage = MOCK["stage"]
    if stage == 0:
        MOCK["stage"] = 1
        return Message("", [ToolCall("mock_1", function=Function(
            "list_files", json.dumps({"path": target}, ensure_ascii=False)))]), {}
    if stage == 1:
        MOCK["stage"] = 2
        return Message("", [ToolCall("mock_2", function=Function(
            "read_file", json.dumps({"path": target.rstrip("/") + "/README.md"}, ensure_ascii=False)))]), {}
    if stage == 2:
        MOCK["stage"] = 3
        return Message("", [ToolCall("mock_3", function=Function("git_status", "{}"))]), {}
    return Message(_mock_answer(tool_msgs, target), []), {}


def _mock_answer(tool_msgs, target):
    files = [x for x in (tool_msgs[0] if len(tool_msgs) > 0 else "").splitlines() if x.strip()]
    readme = tool_msgs[1] if len(tool_msgs) > 1 else ""
    git = tool_msgs[2] if len(tool_msgs) > 2 else ""
    checks = {
        "标题": readme.lstrip().startswith("#"),
        "工具/方法": ("工具" in readme) or ("方法" in readme),
        "运行": "运行" in readme,
        "结果": "结果" in readme,
        "文件": "文件" in readme,
    }
    missing = [k for k, v in checks.items() if not v]
    branch = ""
    clean = ""
    for line in git.splitlines():
        if line.startswith("branch:"):
            branch = line.split(":", 1)[1].strip()
        if line.strip() == "(clean)":
            clean = "clean"
    if not clean:
        clean = "有修改" if git else "未知"
    target_week = target.rstrip("/").split("/")[-1].lower()
    pending = []
    if missing:
        pending.append("README 缺：" + "、".join(missing))
    if not files:
        pending.append("目录为空")
    if clean != "clean":
        pending.append("工作区有未提交修改")
    if branch and branch.lower() != target_week:
        pending.append(f"当前分支 {branch} 与目标 {target_week} 不一致")
    if not any(("results" in x or "outputs/" in x) for x in files):
        pending.append("未发现结果文件")
    pending.append("运行命令和数字一致性需人工确认")
    lines = [
        f"{target_week} 自检",
        f"- 目录：{target}",
        f"- 文件：{len(files)} 个",
        f"- README：{'; '.join(k + '=' + str(v) for k, v in checks.items())}",
        f"- 结果文件：{'有' if any(('results' in x or 'outputs/' in x) for x in files) else '无'}",
        f"- git：branch={branch or '未知'}；{clean}",
        "- 待处理：" + "；".join(pending),
    ]
    return "\n".join(lines)
