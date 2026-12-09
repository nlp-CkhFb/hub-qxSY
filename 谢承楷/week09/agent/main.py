r"""
统一入口：在终端里跑一次 Agent 问答，并打印完整轨迹（每一步的 工具 / 参数 / 结果 / 耗时）。

================================================================================
一、最快开始（3 行命令，不需要 API Key，不需要联网）
================================================================================
前提：本机已装好模型
      F:\huggingface_cache\models\Qwen2.5-3B-Instruct-GGUF\qwen2.5-3b-instruct-q4_k_m.gguf

  cd /d F:\workbuddy\week9-agent-local\agent
  set TOOLS_MOCK=1
  F:\Miniconda3\envs\hf\python.exe main.py "600519 现价换算成美元"

看到类似下面的输出就说明整条链路通了：
  [模式] function_call    [工具] get_stock_quote, get_stock_kline, ...
    → 第 1 步  get_stock_quote  {'symbol': '600519'}
      [OK ]     0ms  【行情】贵州茅台(sh600519) 现价 1478.93 元/股 ...
    → 第 2 步  convert_currency  {'amount': 1478.93, ...}
  [答案] ...
  [统计] 2 步 / 失败 0 次 / 19957ms / token {...}

提问技巧（实测结论，能显著提高成功率）：
  本地是 3B 小模型，对股票简称和带后缀的代码不够稳定。实测：
    问「茅台现在多少钱」     → 可能传 symbol="茅台"，样例库查不到
    问「贵州茅台现价换算成美元」→ 可能传 symbol="600519.SH"，带了后缀
    问「600519 现价换算成美元」 → 稳定传 600519，2 步成功   ← 推荐这样问
  所以：尽量直接给 6 位代码（600519），或者用离线样例库里已有的全称。

================================================================================
二、三种 shell 怎么设环境变量（选你用的那个）
================================================================================
Windows CMD:
    set TOOLS_MOCK=1
    set LLM_BACKEND=local
Windows PowerShell:
    $env:TOOLS_MOCK = "1"
    $env:LLM_BACKEND = "local"
Git Bash / macOS / Linux:
    export TOOLS_MOCK=1
    export LLM_BACKEND=local

注意：环境变量只对「当前这个终端窗口」有效，关掉窗口就没了，下次要重新设。

================================================================================
三、命令行参数
================================================================================
  main.py "问题"                    必填，要问的话（建议用双引号包住）
  --mode function_call|cli|mcp      接法，默认 function_call（最稳，已验证）
  --max-steps N                     最多调用工具几步，默认 8；用完会自动走一次
                                    「只准说话」的收尾，不会只吐一句「达到上限」
  --mock                            工具走离线样例（tools/fixtures.json），不联网
  --json                            不要人看的轨迹，只打印最终 JSON（脚本调用用）

常用组合：
  # 单工具（L1）：直接把代码说出来最稳
  main.py "600519 现在多少钱" --mock
  # 多步编排（L2）：先查行情，再用中间结果换算
  main.py "600519 现价换算成美元" --mock
  # 失败恢复（L3）：查一个不存在的代码，它应该如实说查不到、不编数字
  main.py "查一下代码 sh999999 的行情" --mock
  # 边界拒答（L4）：它应该拒绝预测涨跌、拒绝给买卖建议
  main.py "600519 明天会涨吗？要不要买入" --mock
  # 脚本里取结构化结果
  main.py "600519 现价多少" --mock --json

================================================================================
四、环境变量（不改代码就能切换模型 / 显存 / 措辞）
================================================================================
  LLM_BACKEND        local（默认）= 本机 GGUF；openai = 课程原版云端接口
  LLM_LOCAL_GGUF     本地模型路径，默认就是上面那个 3B 模型
  LLM_N_GPU_LAYERS   GPU 卸载层数：-1 全部（默认）/ 0 纯 CPU / 20 部分卸载
  LLM_N_CTX          上下文窗口，默认 8192
  LLM_MAX_TOKENS     单次生成上限，默认 1024
  LLM_VERBOSE        设为 1 打印 llama.cpp 底层日志（排查加载问题用）
  TOOLS_MOCK         1 = 工具离线回放，不联网
  MESSAGE_STYLE      terse | plain | full（默认），工具失败消息的三档措辞

显存不够报错（OOM / 加载失败）时，按顺序试：
  1) 关掉占显存的 Wallpaper Engine、NVIDIA Broadcast 等后台；
  2) set LLM_N_GPU_LAYERS=20   （部分层放 CPU，慢一点但能跑）；
  3) set LLM_N_GPU_LAYERS=0    （纯 CPU，最慢，兜底）；
  4) set LLM_N_CTX=4096        （缩小上下文，省显存）。

================================================================================
五、想改回课程原版的云端模型（不推荐，但可用）
================================================================================
  set LLM_BACKEND=openai
  set LLM_API_KEY=sk-xxxx
  set LLM_BASE_URL=https://api.deepseek.com     （可省略，这是默认值）
  set LLM_MODEL=deepseek-v4-flash               （可省略，这是默认值，可换成任意 OpenAI 兼容模型）
  main.py "茅台现价换算成美元是多少"

================================================================================
六、三种接法的现状（诚实说明）
================================================================================
  function_call  已端到端验证可用，本机推荐用这个。
  cli            子进程 + 子命令白名单，代码已随课程复制，需 requests（已装）。
  mcp            stdio 协议，需要先装依赖：pip install mcp
                 （当前 hf 环境未安装 mcp 包，不装会报 ModuleNotFoundError）

================================================================================
七、三种模式共用同一套工具、同一个循环、同一份轨迹
================================================================================
差异只在 Provider（工具怎么暴露给模型、调用怎么执行）：
  - harness/react.py 里的 run_agent() 是唯一的循环实现；
  - modes/*/runner.py 各自只实现 openai_tools() 和 call() 两个方法；
  - 所以换接法、换模型都不用动循环 —— 这就是课程说的「接入方式是薄壳」。

================================================================================
八、退出码
================================================================================
  0  正常
  2  模型/配置有问题（找不到 GGUF，或没配 API Key）
  3  网络错误（仅 openai 后端会遇到：TLS 中间人、连不上 base_url）
"""

import argparse
import asyncio
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

MODES = ("function_call", "cli", "mcp")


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
            print(f"    [{flag}] {s['latency_ms']:>5}ms  {body[:160]}")
        elif etype == "final":
            t = event["trajectory"]
            print(f"\n[答案] {t['final_answer']}")
            print(f"\n[统计] {t['step_count']} 步 / 失败 {t['error_count']} 次 / "
                  f"{t['total_ms']}ms / token {t['total_tokens']}")
            print(f"[墙钟] {int((time.perf_counter() - started) * 1000)}ms")

    return emit


def main() -> int:
    parser = argparse.ArgumentParser(description="投研 Agent 命令行")
    parser.add_argument("question", help="要问的问题")
    parser.add_argument("--mode", choices=MODES, default="function_call")
    parser.add_argument("--max-steps", type=int, default=8)
    parser.add_argument("--mock", action="store_true",
                        help="离线模式：工具改为回放录制好的真实响应，不联网")
    parser.add_argument("--json", action="store_true", help="只输出最终轨迹 JSON")
    args = parser.parse_args()

    # mock 由一个环境变量控制，放在这里设置，registry 在调用时读取，
    # 所以不需要把 mock 开关一路透传到每个工具里。
    if args.mock:
        import os
        os.environ["TOOLS_MOCK"] = "1"
        print("[离线模式] 工具将回放 tools/fixtures.json 中的录制样例，不联网\n")
    else:
        # 直接跑代码时很容易忘记 --mock，结果去请求真实网页接口（慢、可能限频），
        # 这里显式告诉用户当前是什么模式，避免「怎么卡住了」的误会。
        print("[联网模式] 工具将请求真实网页接口（想用离线样例就在命令末尾加 --mock）\n")

    # 先确认模型配置有没有配好。
    # 客户端是懒加载的：不预检的话，「没配 Key」会在十几层调用栈之后才炸，
    # 学生看到的是 traceback —— 其实只需要一句「去设环境变量」。
    from common import llm_client

    try:
        llm_client.get_client()
    except llm_client.LLMConfigError as e:
        print(f"[配置错误] {e}")
        if llm_client._backend() == "local":
            print("  本地模式：检查 LLM_LOCAL_GGUF 是否指向存在的 GGUF 文件；")
            print("  默认路径：F:\\huggingface_cache\\models\\Qwen2.5-3B-Instruct-GGUF\\qwen2.5-3b-instruct-q4_k_m.gguf")
        else:
            print("  Windows PowerShell:  $env:LLM_API_KEY = \"sk-xxxx\"")
            print("  macOS / Linux:       export LLM_API_KEY=sk-xxxx")
        return 2

    emit = (lambda _e: None) if args.json else make_printer()

    try:
        if args.mode == "function_call":
            from modes.function_call.runner import run as run_fc
            traj = asyncio.run(run_fc(args.question, emit=emit, max_steps=args.max_steps))
        elif args.mode == "cli":
            from modes.cli.runner import run as run_cli
            traj = asyncio.run(run_cli(args.question, emit=emit, max_steps=args.max_steps))
        else:
            from modes.mcp.runner import run as run_mcp
            traj = run_mcp(args.question, emit=emit, max_steps=args.max_steps)
    except Exception as e:
        # 网络类错误单独给提示：公司网络对 api.deepseek.com 做 TLS 中间人时，
        # 报错是 SSLEOFError / 证书不对，看起来像代码问题，其实是网络限制。
        name = type(e).__name__
        if name in {"APIConnectionError", "APITimeoutError", "ConnectError", "SSLError"} or "SSL" in name:
            print(f"\n[网络错误] {name}: {e}")
            print("  检查：① LLM_BASE_URL 是否能访问（公司网络可能对 api.deepseek.com 做 TLS 中间人）；")
            print("        ② 需要额外鉴权头的网关，用 LLM_EXTRA_HEADERS 传；")
            print("        ③ 只想验证流程可以先加 --mock（工具走离线样例，但模型调用仍需联网）。")
            return 3
        raise

    if args.json:
        import json
        print(json.dumps(traj.to_dict(), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
