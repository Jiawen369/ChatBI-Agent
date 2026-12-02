# -*- coding: utf-8 -*-
"""
FastAPI 异步对话与系统监控路由模块
提供：
1. POST /api/chat/stream : SSE (Server-Sent Events) 实时流式推理、思维链可视化、图表下发与 Token 打字机输出
2. POST /api/chat        : 非流式标准 JSON 接口（便于自动化评测与压测脚本调用）
3. GET  /api/system/status : 实时返回 DB 方言、Redis 缓存命中率、在线实验与 RAG 索引状态
4. DELETE /api/session/{session_id} : 清理指定会话的多轮上下文
"""

import asyncio
import json
import time
from typing import Any, Dict, Optional

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field
from sse_starlette.sse import EventSourceResponse

from app.agent.graph import ChatBIAgentRunner
from app.core.config import get_settings
from app.core.llm import LLMUsageTracker
from app.db.database import get_database
from app.db.redis_store import get_redis_manager
from app.rag.schema_rag import get_schema_rag

router = APIRouter(prefix="/api", tags=["ChatBI Agent"])


class ChatRequest(BaseModel):
    session_id: str = Field(default="default_session", min_length=1, max_length=64)
    query: str = Field(..., min_length=1, max_length=1000)
    use_cache: bool = Field(default=True, description="是否启用 Redis 查询缓存")


@router.get("/system/status")
async def system_status() -> Dict[str, Any]:
    """系统健康度、缓存命中率、数据库与在线实验元数据总览"""
    settings = get_settings()
    db = get_database()
    rag = get_schema_rag()
    redis_mgr = get_redis_manager()
    cache_stats = await redis_mgr.get_cache_stats()

    return {
        "status": "ok",
        "llm_model": settings.llm_model,
        "llm_configured": bool(settings.llm_api_key and settings.llm_api_key != "your_deepseek_api_key_here"),
        "db_dialect": db.dialect,
        "rag_encoder_mode": rag.schema_encoder.mode,
        "table_count": len(rag.schemas),
        "metric_glossary_count": len(rag.metrics),
        "ab_experiments": db.list_ab_experiments(),
        "redis": cache_stats,
    }


@router.delete("/session/{session_id}")
async def clear_session(session_id: str) -> Dict[str, Any]:
    """清空指定会话的 Redis 多轮记忆"""
    redis_mgr = get_redis_manager()
    await redis_mgr.clear_session(session_id)
    return {"status": "cleared", "session_id": session_id}


@router.post("/chat")
async def chat_sync(req: ChatRequest, request: Request) -> Dict[str, Any]:
    """同步 JSON 对话接口（适合外部集成与批量压测）"""
    redis_mgr = get_redis_manager()
    db = get_database()
    client_ip = request.client.host if request.client else "unknown"

    allowed, count = await redis_mgr.check_rate_limit(client_ip)
    if not allowed:
        raise HTTPException(status_code=429, detail=f"请求过于频繁（当前分钟已请求 {count} 次），请稍后再试。")

    t0 = time.perf_counter()
    history = await redis_mgr.get_session_history(req.session_id)

    # 无历史上下文时优先尝试 Redis 缓存命中
    if req.use_cache and not history:
        cached = await redis_mgr.get_cached_answer(req.query, db.dialect)
        if cached:
            cached_resp = dict(cached)
            cached_resp["cache_hit"] = True
            cached_resp["total_elapsed_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
            await redis_mgr.append_session_turn(req.session_id, {
                "user_query": req.query,
                "standalone_query": cached_resp.get("standalone_query", req.query),
                "sql": cached_resp.get("safe_sql", ""),
                "answer_summary": cached_resp.get("final_answer", "")[:240],
            })
            return cached_resp

    tracker = LLMUsageTracker()
    runner = ChatBIAgentRunner(tracker=tracker)
    final_state = await runner.run(
        user_query=req.query,
        session_id=req.session_id,
        history=history,
        stream_final_answer=False,
    )

    total_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    response_payload = {
        "session_id": req.session_id,
        "user_query": req.query,
        "standalone_query": final_state.get("standalone_query", req.query),
        "route": final_state.get("route", "sql_analysis"),
        "rag_tables": final_state.get("rag_tables", []),
        "rag_metrics": final_state.get("rag_metrics", []),
        "safe_sql": final_state.get("safe_sql", ""),
        "sql_result": final_state.get("sql_result"),
        "ab_result": final_state.get("ab_result"),
        "chart_spec": final_state.get("chart_spec"),
        "final_answer": final_state.get("final_answer", ""),
        "trace_steps": final_state.get("trace_steps", []),
        "retry_count": final_state.get("retry_count", 0),
        "usage": final_state.get("usage", {}),
        "cache_hit": False,
        "total_elapsed_ms": total_ms,
    }

    await redis_mgr.append_session_turn(req.session_id, {
        "user_query": req.query,
        "standalone_query": response_payload["standalone_query"],
        "sql": response_payload["safe_sql"],
        "answer_summary": response_payload["final_answer"][:240],
    })

    # 仅缓存执行无报错的 SQL 或 A/B 分析结果；首轮无历史时同时以原始问句与重写问句双 Key 写入，避免指代重写导致读缓存穿透
    if req.use_cache and not final_state.get("sql_error") and response_payload["route"] in ("sql_analysis", "ab_diagnostic"):
        await redis_mgr.set_cached_answer(response_payload["standalone_query"], db.dialect, response_payload)
        if not history and req.query.strip() != response_payload["standalone_query"].strip():
            await redis_mgr.set_cached_answer(req.query, db.dialect, response_payload)

    return response_payload


@router.post("/chat/stream")
async def chat_stream(req: ChatRequest, request: Request) -> EventSourceResponse:
    """
    核心 SSE 流式对话接口：
    实时推送事件类型：
    - step       : LangGraph 节点执行进度（意图路由 / RAG 召回 / SQL 生成与反思重试 / AST 执行 / A/B 诊断）
    - sql_result : 确定性 SQL 查询结果表 + ECharts 图表规格
    - ab_result  : 确定性 A/B 诊断 JSON + ECharts 图表规格
    - token      : LLM 最终商业解读流式打字机 Token
    - done       : 全流程收尾（附带 Token 消耗、端到端耗时、是否命中 Redis 缓存）
    - error      : 异常信息
    """
    redis_mgr = get_redis_manager()
    db = get_database()
    client_ip = request.client.host if request.client else "unknown"

    allowed, count = await redis_mgr.check_rate_limit(client_ip)
    if not allowed:
        raise HTTPException(status_code=429, detail=f"请求过于频繁（当前分钟已请求 {count} 次），请稍后再试。")

    async def event_generator():
        t0 = time.perf_counter()
        history = await redis_mgr.get_session_history(req.session_id)

        # 1. 首轮直查 Redis 缓存（演示毫秒级缓存极速响应）
        if req.use_cache and not history:
            cached = await redis_mgr.get_cached_answer(req.query, db.dialect)
            if cached:
                yield {
                    "event": "step",
                    "data": json.dumps(
                        {
                            "stage": "cache",
                            "status": "done",
                            "message": "⚡ 命中 Redis 查询缓存，跳过 LLM 与数仓重复计算！",
                            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                        },
                        ensure_ascii=False,
                    ),
                }
                if cached.get("sql_result"):
                    yield {
                        "event": "sql_result",
                        "data": json.dumps(
                            {
                                "sql": cached.get("safe_sql", ""),
                                "result": cached["sql_result"],
                                "chart_spec": cached.get("chart_spec"),
                            },
                            ensure_ascii=False,
                        ),
                    }
                if cached.get("ab_result"):
                    yield {
                        "event": "ab_result",
                        "data": json.dumps(
                            {
                                "ab_result": cached["ab_result"],
                                "chart_spec": cached.get("chart_spec"),
                            },
                            ensure_ascii=False,
                        ),
                    }
                yield {
                    "event": "token",
                    "data": json.dumps({"content": cached.get("final_answer", "")}, ensure_ascii=False),
                }
                await redis_mgr.append_session_turn(req.session_id, {
                    "user_query": req.query,
                    "standalone_query": cached.get("standalone_query", req.query),
                    "sql": cached.get("safe_sql", ""),
                    "answer_summary": cached.get("final_answer", "")[:240],
                })
                yield {
                    "event": "done",
                    "data": json.dumps(
                        {
                            "cache_hit": True,
                            "total_elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                            "usage": {"total_tokens": 0, "llm_calls": 0, "saved_by_cache": True},
                        },
                        ensure_ascii=False,
                    ),
                }
                return

        # 2. 未命中缓存：通过异步队列实时桥接 LangGraph 节点事件到 SSE 响应流
        queue: asyncio.Queue = asyncio.Queue()

        async def emitter(event_type: str, data: Dict[str, Any]) -> None:
            await queue.put((event_type, data))

        async def worker():
            try:
                tracker = LLMUsageTracker()
                runner = ChatBIAgentRunner(emitter=emitter, tracker=tracker)
                final_state = await runner.run(
                    user_query=req.query,
                    session_id=req.session_id,
                    history=history,
                    stream_final_answer=True,
                )
                total_ms = round((time.perf_counter() - t0) * 1000.0, 1)

                # 写入 Redis 多轮会话记忆
                await redis_mgr.append_session_turn(req.session_id, {
                    "user_query": req.query,
                    "standalone_query": final_state.get("standalone_query", req.query),
                    "sql": final_state.get("safe_sql", ""),
                    "answer_summary": final_state.get("final_answer", "")[:240],
                })

                # 写入 Redis 查询结果缓存（首轮无历史时双 Key 索引，彻底消除重写引起的缓存穿透）
                if req.use_cache and not final_state.get("sql_error") and final_state.get("route") in ("sql_analysis", "ab_diagnostic"):
                    cache_payload = {
                        "standalone_query": final_state.get("standalone_query", req.query),
                        "route": final_state.get("route"),
                        "safe_sql": final_state.get("safe_sql", ""),
                        "sql_result": final_state.get("sql_result"),
                        "ab_result": final_state.get("ab_result"),
                        "chart_spec": final_state.get("chart_spec"),
                        "final_answer": final_state.get("final_answer", ""),
                    }
                    await redis_mgr.set_cached_answer(cache_payload["standalone_query"], db.dialect, cache_payload)
                    if not history and req.query.strip() != cache_payload["standalone_query"].strip():
                        await redis_mgr.set_cached_answer(req.query, db.dialect, cache_payload)

                await queue.put((
                    "done",
                    {
                        "cache_hit": False,
                        "total_elapsed_ms": total_ms,
                        "retry_count": final_state.get("retry_count", 0),
                        "usage": final_state.get("usage", {}),
                    },
                ))
            except Exception as exc:
                await queue.put(("error", {"message": str(exc)}))
            finally:
                await queue.put((None, None))

        task = asyncio.create_task(worker())
        try:
            while True:
                event_type, data = await queue.get()
                if event_type is None:
                    break
                yield {
                    "event": event_type,
                    "data": json.dumps(data, ensure_ascii=False),
                }
        finally:
            if not task.done():
                task.cancel()

    return EventSourceResponse(event_generator())
