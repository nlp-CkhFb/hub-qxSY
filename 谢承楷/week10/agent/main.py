r"""
AI 鸡蛋雷达 —— 用 websearch 找出近期哪些 AI 平台在发免费额度。

================================================================================
这是什么
================================================================================
一个本地运行的简易 Agent（Agent = Model + Harness）：
  - 大脑：本机 Qwen2.5-3B-Instruct GGUF（llama.cpp，不联网、不需要 API Key）
  - 工具：web_search（Bing RSS 搜索）、fetch_page（抓网页正文核实）
  - 循环：harness/react.py（沿用 week9 的 ReAct 循环，一行没改）

问它「近期有哪些 AI 发了免费额度」，它会自己搜多组关键词 -> 看结果 ->
必要时打开链接核实 -> 汇总成一份带来源链接和日期的清单。

================================================================================
怎么直接运行（在 agent 目录下）
================================================================================
  cd /d F:\workbuddy\week10\agent

  # 不带问题 = 用默认问题「近期有哪些 AI 平台在发免费额度」
  F:\Miniconda3\envs\hf\python.exe main.py

  # 带自己的问题
  F:\Miniconda3\envs\hf\python.exe main.py "查一下 Gemini 和 DeepSeek 最近有没有免费 API 额度"

  # 只看最终 JSON（脚本调用用）
  F:\Miniconda3\envs\hf\python.exe main.py --json

  # 控制最多搜几步（默认 8）
  F:\Miniconda3\envs\hf\python.exe main.py --max-steps 6

注意：这个 agent 的 web_search 是**真联网**的，没有离线 mock 模式。
      上不了网时工具会返回「调用失败」并如实写进答案，不会编造结果。

================================================================================
环境变量（都在 common/llm_client.py 里读取）
================================================================================
  LLM_LOCAL_GGUF     本地 GGUF 路径（默认 Qwen2.5-3B-Instruct-Q4_K_M）
  LLM_N_GPU_LAYERS   GPU 卸载层数，-1 全部 / 0 纯 CPU / 20 部分（默认 -1）
  LLM_N_CTX          上下文窗口，默认 8192（搜索结果比较占上下文，别设太小）
  LLM_MAX_TOKENS     单次生成上限，默认 1024
  LLM_BACKEND        local（默认）| openai
  （openai 后端：LLM_API_KEY / LLM_BASE_URL / LLM_MODEL，同 week9）

显存不够时：先设 LLM_N_GPU_LAYERS=20，再不行设 0 用纯 CPU。
搜索无结果 / 网络问题时：先用 python tools/web_search.py "关键词" 单独自检工具。

================================================================================
退出码
================================================================================
  0 正常；2 模型/配置问题
"""

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

DEFAULT_QUESTION = (
    "搜索近期有哪些 AI 平台在发放免费额度、免费 API、免费试用之类的福利，"
    "整理成一份清单，注明来源链接和信息日期。"
)


def make_printer() -> callable:
    """命令行下的轨迹打印：每步一行，失败步骤标出 error_type。"""
    started = time.perf_counter()

    def emit(event: dict) -> None:
        etype = event.get("type")
        if etype == "start":
            print(f"\n[模式] {event['mode']}    [工具] {', '.join(event['tools'])}\n")
        elif etype == "tool_start":
            args = event.get("args") or {}
            print(f"  → 第 {event['step']} 步  {event['tool']}  {args}")
        elif etype == "step":
            s = event["step"]
            flag = "OK " if s["ok"] else f"ERR({s['error_type']})"
            body = (s["observation"] or "").replace("\n", " | ")
            print(f"    [{flag}] {s['latency_ms']:>5}ms  {body[:200]}")
        elif etype == "final":
            t = event["trajectory"]
            print(f"\n[答案]\n{t['final_answer']}")
            print(f"\n[统计] {t['step_count']} 步 / 失败 {t['error_count']} 次 / "
                  f"{t['total_ms']}ms / token {t['total_tokens']}")
            print(f"[墙钟] {int((time.perf_counter() - started) * 1000)}ms")

    return emit


class WebSearchProvider:
    """Function Calling 接法：结构化 schema + 进程内函数调用。"""
    name = "function_call"

    def openai_tools(self) -> list[dict]:
        from tools import registry
        return registry.get_specs()

    async def call(self, tool_name: str, args: dict) -> dict:
        from tools import registry
        return registry.dispatch(tool_name, args)


def main() -> int:
    parser = argparse.ArgumentParser(description="AI 鸡蛋雷达：搜索近期 AI 免费额度")
    parser.add_argument("question", nargs="?", default=DEFAULT_QUESTION,
                        help="要问的问题；不填用默认的「近期有哪些 AI 免费额度」")
    parser.add_argument("--max-steps", type=int, default=8)
    parser.add_argument("--json", action="store_true", help="只输出最终轨迹 JSON")
    args = parser.parse_args()

    from common import llm_client

    try:
        llm_client.get_client()
    except llm_client.LLMConfigError as e:
        print(f"[配置错误] {e}")
        if llm_client._backend() == "local":
            print("  本地模式：检查 LLM_LOCAL_GGUF 是否指向存在的 GGUF 文件。")
        else:
            print("  Windows PowerShell:  $env:LLM_API_KEY = \"sk-xxxx\"")
        return 2

    from harness.react import run_agent

    emit = (lambda _e: None) if args.json else make_printer()
    traj = asyncio.run(run_agent(args.question, WebSearchProvider(),
                                 max_steps=args.max_steps, emit=emit))

    if args.json:
        print(json.dumps(traj.to_dict(), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
