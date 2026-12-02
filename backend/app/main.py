# -*- coding: utf-8 -*-
"""
ChatBI-Agent FastAPI 异步应用主入口
启动命令：
  cd ChatBI-Agent/backend
  uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
"""

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from app.api.chat import router as chat_router
from app.core.config import PROJECT_ROOT, get_settings
from app.db.database import get_database
from app.db.redis_store import get_redis_manager
from app.rag.schema_rag import get_schema_rag


@asynccontextmanager
async def lifespan(app: FastAPI):
    """应用生命周期管理：预热数据库连接池、混合 RAG 索引与异步 Redis"""
    settings = get_settings()
    db = get_database()
    rag = get_schema_rag()
    redis_mgr = get_redis_manager()
    redis_ok = await redis_mgr.init()

    print("=" * 64)
    print("🚀 ChatBI-Agent 企业级智能数据分析与实验诊断服务已启动")
    print(f"   • LLM 模型       : {settings.llm_model} ({settings.llm_base_url})")
    print(f"   • 数据库方言     : {db.dialect.upper()}")
    print(f"   • RAG 编码引擎   : {rag.schema_encoder.mode} ({len(rag.schemas)}张表 / {len(rag.metrics)}条指标口径)")
    print(f"   • Redis 状态     : {'已连接' if redis_ok else '内存降级模式'}")
    print("   • Web 分析台地址 : http://127.0.0.1:8000")
    print("=" * 64)
    yield
    await redis_mgr.close()


app = FastAPI(
    title="ChatBI-Agent API",
    description="企业级 Text-to-SQL、混合检索 RAG 与确定性 A/B 实验诊断智能体后端",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(chat_router)

FRONTEND_INDEX = PROJECT_ROOT / "frontend" / "index.html"


@app.get("/", include_in_schema=False)
async def serve_frontend():
    """托管极简现代 ChatBI Web 交互工作台"""
    if FRONTEND_INDEX.exists():
        return FileResponse(str(FRONTEND_INDEX))
    return {"message": "ChatBI-Agent API is running. Visit /docs for Swagger UI."}
