"""
Web 服务：派发子代理 Harness 观察台（第 12 周作业）。

这一版只做一件事：让模型自己决定何时联网搜索、何时读原文，并把每一步摊开给人看。
网页上两个面板：
  /agent  走一次完整 ReAct 问答，SSE 流式返回每一步（工具 / 参数 / 观察 / 耗时）与最终答案
  /meta   工具清单与示例问题

为什么没有预热：联网工具是纯网络调用，没有本地 embedding / FAISS 冷启动，
所以启动即用，不需要 teacher 版那套 90 秒预热。

启动：
  export LLM_API_KEY=sk-xxx          # macOS/Linux；Windows 用 $env:
  export TAVILY_API_KEY=tvly-xxx
  uvicorn service.app:app --host 127.0.0.1 --port 8000
  # 浏览器打开 http://127.0.0.1:8000
"""

from __future__ import annotations

import asyncio
import json
import os
import threading
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel

from common import llm_client

STATIC_DIR = Path(__file__).parent / "static"

STATUS = {"llm_key": False, "tavily_key": False}
STATUS["llm_key"] = bool((os.getenv("LLM_API_KEY") or os.getenv("DEEPSEEK_API_KEY") or "").strip())
STATUS["tavily_key"] = bool((os.getenv("TAVILY_API_KEY") or "").strip())


@asynccontextmanager
async def lifespan(app: FastAPI):
    print(f"联网搜索 Agent 就绪 · LLM key={STATUS['llm_key']} · Tavily key={STATUS['tavily_key']}")
    yield


app = FastAPI(title="派发子代理 Harness · 第 12 周作业", lifespan=lifespan)


class AgentRequest(BaseModel):
    question: str
    max_steps: int = 8
    no_tools: bool = False          # 对照组：不给工具，看模型纯靠记忆的表现


# ---------------------------------------------------------------- 基础路由

@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
def health():
    return {"ok": True, **STATUS}


@app.get("/meta")
def meta():
    """页面初始化用：工具清单、示例问题、配置状态。"""
    from tools import registry
    return {
        "status": STATUS,
        "tools": [{"name": t["name"], "description": t["description"],
                   "params": t["params"], "required": t["required"]}
                  for t in registry.get_specs()],
        "examples": [
            {"q": "对比国内专病库建设规范与 ICD-11 中文版的最新公开要点，分别给出带链接的结论",
             "note": "多路核查：应派子代理并行查"},
            {"q": "专病库建设规范最新版的要点有哪些？", "note": "单步检索：直接搜，不必派子代理"},
            {"q": "我这个化验单该怎么用药？", "note": "拒答题：超出能力边界，不派子代理也不查"},
        ],
    }


# ---------------------------------------------------------------- Agent 主流程

@app.post("/agent")
async def agent(req: AgentRequest):
    """走一次 ReAct 问答，SSE 流式返回每一步。"""
    from harness.react import run_agent
    from harness.react import NoToolProvider
    from modes.function_call.runner import FunctionCallProvider

    provider = NoToolProvider() if req.no_tools else FunctionCallProvider()
    queue: asyncio.Queue = asyncio.Queue()
    loop = asyncio.get_running_loop()

    def emit(event: dict) -> None:
        loop.call_soon_threadsafe(queue.put_nowait, event)

    def worker() -> None:
        try:
            from tools import registry
            emit({"type": "meta", "question": req.question,
                  "mode": "no_tools" if req.no_tools else "function_call",
                  "tools": [t["name"] for t in registry.get_specs()] if not req.no_tools else [],
                  "tool_docs": [{"name": t["name"], "description": t["description"]}
                                for t in registry.get_specs()] if not req.no_tools else []})
            traj = asyncio.run(run_agent(req.question, provider,
                                         max_steps=req.max_steps, emit=emit))
            emit({"type": "summary", "turns": getattr(traj, "step_count", 0),
                  "errors": getattr(traj, "error_count", 0)})
        except Exception as e:
            emit({"type": "error", "message": f"{type(e).__name__}: {e}"})
        finally:
            emit({"type": "end"})

    threading.Thread(target=worker, daemon=True).start()

    async def gen():
        while True:
            event = await queue.get()
            yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
            if event.get("type") == "end":
                break

    return StreamingResponse(gen(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache",
                                      "X-Accel-Buffering": "no"})
