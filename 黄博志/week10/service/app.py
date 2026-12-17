"""FastAPI service and static web UI for the online RAG.

Run from the project root:
    python -m service.app
    python -m service.app --host 0.0.0.0 --port 8000

The service intentionally defaults to 127.0.0.1.  It has no authentication and
can call paid/rate-limited model and search APIs, so do not expose it publicly.
"""

from __future__ import annotations

import argparse
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from common.llm_client import LLMClient, LLMConfigError
from knowledge.pipeline import RAGSettings, WebRAG
from knowledge.web_search import provider_names

BASE_DIR = Path(__file__).resolve().parents[1]
STATIC_DIR = BASE_DIR / "static"


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    retrieve_only: bool = False
    provider: str = Field(default="bing", pattern="^(bing|eastmoney|auto|tavily)$")
    fetch_top: int = Field(default=5, ge=1, le=8)
    top_k: int = Field(default=6, ge=1, le=12)
    max_sources: int = Field(default=5, ge=1, le=10)
    rewrite: bool = True


class AppState:
    def __init__(self) -> None:
        self.llm: LLMClient | None = None
        self.llm_error = ""
        self.default_provider = (
            os.getenv("WEB_RAG_PROVIDER")
            or os.getenv("SEARCH_PROVIDER")
            or "bing"
        )
        if self.default_provider not in provider_names():
            self.default_provider = "bing"


state = AppState()


def load_llm() -> None:
    if os.getenv("WEB_RAG_DISABLE_LLM", "").lower() in {"1", "true", "yes"}:
        state.llm = None
        state.llm_error = "WEB_RAG_DISABLE_LLM 已设置，模型生成被禁用。"
        return
    dsh_account = os.getenv("WEB_RAG_DSH_ACCOUNT", "1").lower() not in {"0", "false", "no"}
    try:
        state.llm = LLMClient.from_env(
            model=os.getenv("WEB_RAG_MODEL") or os.getenv("LLM_MODEL"),
            base_url=os.getenv("WEB_RAG_BASE_URL") or os.getenv("LLM_BASE_URL"),
            dsh_account=dsh_account,
        )
        state.llm_error = ""
    except LLMConfigError as exc:
        state.llm = None
        state.llm_error = str(exc)


@asynccontextmanager
async def lifespan(_: FastAPI):
    load_llm()
    yield


app = FastAPI(
    title="Web RAG · 联网检索问答",
    description="Search -> fetch -> chunk -> BM25 -> cited answer",
    version="1.0.0",
    lifespan=lifespan,
)

# Local-only demo: no credentials are issued by this service.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
def health() -> dict[str, Any]:
    llm = state.llm
    return {
        "ok": True,
        "llm": {
            "configured": llm is not None,
            "model": getattr(llm, "model", None),
            "auth_mode": getattr(llm, "auth_mode", None),
            "error": state.llm_error,
        },
        "search": {
            "default_provider": state.default_provider,
            "providers": provider_names(),
            "tavily_configured": bool(os.getenv("TAVILY_API_KEY")),
            "bing_requires_key": False,
        },
        "version": "1.0.0",
    }


@app.get("/api/status")
def status() -> dict[str, Any]:
    return {
        "ok": True,
        "llm_configured": state.llm is not None,
        "search_provider": state.default_provider,
    }


@app.post("/api/ask")
def ask(request: AskRequest) -> dict[str, Any]:
    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=422, detail="问题不能为空。")
    if request.retrieve_only and request.rewrite:
        # Retrieval-only requests must not spend an LLM call on query planning.
        request.rewrite = False

    settings = RAGSettings(
        fetch_top=request.fetch_top,
        top_k=request.top_k,
        max_sources=request.max_sources,
        search_provider=request.provider,
        rewrite=request.rewrite,
    )
    rag = WebRAG(state.llm)
    try:
        result = rag.run(question, settings, retrieve_only=request.retrieve_only)
    except Exception as exc:  # Last-resort guard; WebRAG normally returns a result.
        raise HTTPException(status_code=500, detail=f"流水线异常：{type(exc).__name__}: {exc}") from exc

    result["meta"]["request"] = {
        "retrieve_only": request.retrieve_only,
        "provider": request.provider,
        "fetch_top": request.fetch_top,
        "top_k": request.top_k,
        "max_sources": request.max_sources,
        "rewrite": request.rewrite,
    }
    return result


def main() -> int:
    import uvicorn

    parser = argparse.ArgumentParser(description="启动联网 RAG Web 服务")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--reload", action="store_true")
    args = parser.parse_args()
    if args.reload:
        uvicorn.run("service.app:app", host=args.host, port=args.port, reload=True)
    else:
        uvicorn.run(app, host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
