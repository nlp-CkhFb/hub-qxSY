import os
from typing import Optional
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from search_agent import SearchAgent


LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://api.deepseek.com")
LLM_API_KEY = os.getenv("LLM_API_KEY", "sk-1c06c0f9dc10408ebaba23492cd61294")
LLM_MODEL = os.getenv("LLM_MODEL", "deepseek-flash")

search_agent = SearchAgent(
    base_url=LLM_BASE_URL,
    api_key=LLM_API_KEY,
    model_name=LLM_MODEL,
)


class SearchResponse(BaseModel):
    query: str
    result: str


@asynccontextmanager
async def lifespan(app: FastAPI):
    print(f"[启动] FastAPI 服务启动, 模型: {LLM_MODEL}")
    yield
    print("[关闭] FastAPI 服务关闭")


app = FastAPI(title="NLP Week10 搜索 Agent", version="1.0.0", lifespan=lifespan)


@app.get("/health")
async def health():
    return {"status": "ok", "model": LLM_MODEL}


@app.get("/search", response_model=SearchResponse)
async def search(query: str, model: Optional[str] = None):
    if not query or not query.strip():
        raise HTTPException(status_code=400, detail="query 不能为空")

    try:
        agent = search_agent
        if model and model != LLM_MODEL:
            agent = SearchAgent(
                base_url=LLM_BASE_URL,
                api_key=LLM_API_KEY,
                model_name=model,
            )
        result = agent.search(query)
        content = result if isinstance(result, str) else getattr(result, "content", str(result))
        return SearchResponse(query=query, result=content)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    return JSONResponse(
        status_code=500,
        content={"detail": str(exc)},
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)