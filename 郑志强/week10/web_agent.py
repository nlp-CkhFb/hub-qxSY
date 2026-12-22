# web_agent.py（放在项目根目录，与 main.py 同级）
from __future__ import annotations
import argparse
import asyncio
import json
import os
import sys
import warnings
from datetime import datetime
from pathlib import Path

# 屏蔽 jieba/pkg_resources 的弃用警告，避免终端刷屏
warnings.filterwarnings("ignore", message=".*pkg_resources.*")

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import llm_client
from harness.react import run_agent
from tools import registry, web_search


class WebProvider:
    name = "function_call_web"

    def openai_tools(self) -> list[dict]:
        base = [
            s for s in registry.get_python_schema()
            if s.get("function", {}).get("name") != "web_search"
        ]
        return base + [web_search.WEB_SEARCH_SPEC]

    async def call(self, tool_name: str, args: dict) -> dict:
        # 本地缺少 Qwen embedding 模型时，默认直接走 BM25，避免每次先报错再降级
        if tool_name == "search_report":
            args = dict(args or {})
            if not args.get("mode") or args.get("mode") == "hybrid":
                args["mode"] = "bm25"
        if tool_name == "web_search":
            try:
                return await asyncio.to_thread(web_search.web_search, **args)
            except TypeError as e:
                return {"ok": False, "content": f"参数不匹配：{e}",
                        "error_type": "exec_error", "latency_ms": 0, "data": None}
            except Exception as e:
                return {"ok": False, "content": f"工具执行异常：{type(e).__name__}: {e}",
                        "error_type": "exec_error", "latency_ms": 0, "data": None}
        return await asyncio.to_thread(registry.dispatch, tool_name, args)


def make_printer():
    def emit(event: dict) -> None:
        t = event.get("type")
        if t == "start":
            print(f"\n[模式] {event['mode']}    [工具] {', '.join(event['tools'])}\n")
        elif t == "tool_start":
            print(f"  → 第 {event['step']} 步  {event['tool']}  {event.get('args')}")
        elif t == "step":
            s = event["step"]
            flag = "OK " if s["ok"] else f"ERR({s['error_type']})"
            obs = (s.get("observation") or "").replace("\n", " | ")
            print(f"    [{flag}] {s['latency_ms']:>5}ms  {obs[:200]}")
        elif t == "final":
            tr = event["trajectory"]
            print(f"\n[答案] {tr['final_answer']}")
            print(f"\n[统计] {tr['step_count']} 步 / 失败 {tr['error_count']} 次 / "
                  f"{tr['total_ms']}ms / token {tr['total_tokens']}")
    return emit


async def _run(question: str, max_steps: int, emit):
    return await run_agent(question, WebProvider(), max_steps=max_steps, emit=emit)


def _save_traj(traj, out_path: str = "") -> Path:
    """自动保存轨迹 JSON 到 outputs/，返回保存路径。"""
    root = Path(__file__).resolve().parent
    if out_path:
        p = Path(out_path)
        if not p.is_absolute():
            p = root / p
        p.parent.mkdir(parents=True, exist_ok=True)
    else:
        out_dir = root / "outputs"
        out_dir.mkdir(exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        p = out_dir / f"traj_{ts}.json"
    with open(p, "w", encoding="utf-8") as f:
        json.dump(traj.to_dict(), f, ensure_ascii=False, indent=2)
    print(f"\n[JSON已保存] {p}")
    return p


def _load_dotenv():
    p = Path(__file__).resolve().parent / ".env"
    if not p.exists():
        return
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def _print_config():
    llm_ok = bool(os.getenv("LLM_API_KEY") or os.getenv("DEEPSEEK_API_KEY"))
    provider = os.getenv("SEARCH_PROVIDER", "ddg")
    key_name = {
        "bocha": "BOCHA_API_KEY",
        "tavily": "TAVILY_API_KEY",
        "serper": "SERPER_API_KEY",
        "ddg": None,
    }.get(provider.lower())
    if key_name:
        search_ok = bool(os.getenv(key_name))
        key_msg = f"{key_name}={'已设置' if search_ok else '未设置'}"
    else:
        search_ok = True
        key_msg = "免 key"
    print(f"[配置] LLM_API_KEY={'已设置' if llm_ok else '未设置'} | "
          f"SEARCH_PROVIDER={provider} | {key_msg}")


def main() -> int:
    _load_dotenv()

    parser = argparse.ArgumentParser()
    parser.add_argument("question", nargs="?", default="", help="不填则进入交互模式")
    parser.add_argument("--max-steps", type=int, default=8)
    parser.add_argument("--json", action="store_true", help="同时把 JSON 打印到终端")
    parser.add_argument("--out", type=str, default="", help="json_web_search.json")
    args = parser.parse_args()

    try:
        llm_client.get_client()
    except llm_client.LLMConfigError as e:
        print(f"[配置错误] {e}")
        return 2

    _print_config()

    # 交互模式：直接点运行即可；每次问答自动保存 JSON
    if not args.question:
        print("进入交互模式：输入问题回车；输入 exit / q 退出。每次回答会自动保存到 outputs/")
        while True:
            try:
                q = input("\n问题> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not q or q.lower() in {"exit", "quit", "q"}:
                break
            emit = (lambda _e: None) if args.json else make_printer()
            traj = asyncio.run(_run(q, args.max_steps, emit))
            _save_traj(traj, args.out)
            if args.json:
                print(json.dumps(traj.to_dict(), ensure_ascii=False, indent=2))
        return 0

    emit = (lambda _e: None) if args.json else make_printer()
    traj = asyncio.run(_run(args.question, args.max_steps, emit))
    _save_traj(traj, args.out)
    if args.json:
        print(json.dumps(traj.to_dict(), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())