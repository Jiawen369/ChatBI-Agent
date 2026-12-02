# -*- coding: utf-8 -*-
"""
Redis 异步会话记忆、查询结果缓存与 API 限流模块
特性：
1. 原生连接本地 Redis（显式使用 RESP2 协议，兼容 Windows Redis 服务）
2. 优雅降级：若 Redis 不可用则自动无缝切回进程内内存存储，保证服务零崩溃
3. 提供：多轮对话历史存储、规范化查询缓存（带命中率监控）、分钟级滑动计数限流
"""

import hashlib
import json
import re
import time
from typing import Any, Dict, List, Optional, Tuple

import redis.asyncio as aioredis

from app.core.config import get_settings


def normalize_query_key(question: str, dialect: str, has_history: bool = False) -> Optional[str]:
    """
    生成用于缓存查找的规范化哈希 Key。
    注意：包含多轮上下文指代的问题需在指代消解（Standalone Query Rewrite）后再参与缓存查找。
    """
    if has_history:
        return None
    cleaned = re.sub(r"\s+", " ", question.strip().lower())
    cleaned = re.sub(r"[？?！!。.,，]+$", "", cleaned)
    digest = hashlib.sha256(f"{dialect}::{cleaned}".encode("utf-8")).hexdigest()[:24]
    return f"chatbi:cache:q:{digest}"


class RedisStateManager:
    """企业级异步 Redis 状态与缓存管理器"""

    def __init__(self) -> None:
        self.settings = get_settings()
        self._redis: Optional[aioredis.Redis] = None
        self._connected: bool = False
        # 优雅降级用的内存字典
        self._mem_sessions: Dict[str, List[Dict[str, Any]]] = {}
        self._mem_cache: Dict[str, Tuple[float, Dict[str, Any]]] = {}
        self._mem_stats: Dict[str, int] = {"cache_hits": 0, "cache_misses": 0}

    async def init(self) -> bool:
        """初始化异步 Redis 连接池并做 PING 探活"""
        if not self.settings.redis_enabled:
            self._connected = False
            return False
        try:
            self._redis = aioredis.Redis(
                host=self.settings.redis_host,
                port=self.settings.redis_port,
                db=self.settings.redis_db,
                password=self.settings.redis_password or None,
                decode_responses=True,
                protocol=2,  # 显式 RESP2，避免老版本 Redis 服务器 HELLO 告警
                socket_connect_timeout=2,
                socket_timeout=3,
            )
            await self._redis.ping()
            self._connected = True
            return True
        except Exception as exc:
            print(f"[Redis Warning] 无法连接 Redis ({exc})，已降级为内存模式。")
            self._connected = False
            self._redis = None
            return False

    async def close(self) -> None:
        if self._redis is not None:
            await self._redis.aclose()
            self._redis = None
            self._connected = False

    @property
    def is_redis_active(self) -> bool:
        return self._connected and self._redis is not None

    # -------------------- 1. 多轮对话会话记忆 --------------------

    async def get_session_history(self, session_id: str, max_turns: int = 6) -> List[Dict[str, Any]]:
        """获取指定会话最近 N 轮结构化历史（用户提问、重写后的问题、SQL、结论摘要）"""
        key = f"chatbi:session:{session_id}"
        if self.is_redis_active:
            try:
                raw_items = await self._redis.lrange(key, -max_turns, -1)
                return [json.loads(item) for item in raw_items]
            except Exception:
                pass
        return self._mem_sessions.get(session_id, [])[-max_turns:]

    async def append_session_turn(self, session_id: str, turn_data: Dict[str, Any]) -> None:
        """追加一轮对话记录并刷新 TTL"""
        key = f"chatbi:session:{session_id}"
        payload = json.dumps(turn_data, ensure_ascii=False)
        if self.is_redis_active:
            try:
                pipe = self._redis.pipeline()
                pipe.rpush(key, payload)
                pipe.ltrim(key, -20, -1)  # 仅保留最近 20 轮，防止内存无限增长
                pipe.expire(key, self.settings.redis_session_ttl)
                await pipe.execute()
                return
            except Exception:
                pass
        hist = self._mem_sessions.setdefault(session_id, [])
        hist.append(turn_data)
        if len(hist) > 20:
            self._mem_sessions[session_id] = hist[-20:]

    async def clear_session(self, session_id: str) -> None:
        """清空指定会话历史"""
        key = f"chatbi:session:{session_id}"
        if self.is_redis_active:
            try:
                await self._redis.delete(key)
            except Exception:
                pass
        self._mem_sessions.pop(session_id, None)

    # -------------------- 2. 查询结果缓存与命中率监控 --------------------

    async def get_cached_answer(self, standalone_query: str, dialect: str) -> Optional[Dict[str, Any]]:
        """根据指代消解后的独立查询语句检索缓存"""
        if not self.settings.enable_semantic_cache:
            return None
        cache_key = normalize_query_key(standalone_query, dialect, has_history=False)
        if not cache_key:
            return None

        if self.is_redis_active:
            try:
                val = await self._redis.get(cache_key)
                if val:
                    await self._redis.incr("chatbi:stats:cache_hits")
                    return json.loads(val)
                await self._redis.incr("chatbi:stats:cache_misses")
                return None
            except Exception:
                pass

        item = self._mem_cache.get(cache_key)
        if item and item[0] > time.time():
            self._mem_stats["cache_hits"] += 1
            return item[1]
        self._mem_stats["cache_misses"] += 1
        return None

    async def set_cached_answer(self, standalone_query: str, dialect: str, result_payload: Dict[str, Any]) -> None:
        """将验证通过的完整分析结果写入缓存"""
        if not self.settings.enable_semantic_cache:
            return
        cache_key = normalize_query_key(standalone_query, dialect, has_history=False)
        if not cache_key:
            return

        serialized = json.dumps(result_payload, ensure_ascii=False)
        if self.is_redis_active:
            try:
                await self._redis.setex(cache_key, self.settings.redis_cache_ttl, serialized)
                return
            except Exception:
                pass
        self._mem_cache[cache_key] = (time.time() + self.settings.redis_cache_ttl, result_payload)

    async def get_cache_stats(self) -> Dict[str, Any]:
        """获取实时缓存命中率与系统统计指标"""
        hits, misses = 0, 0
        if self.is_redis_active:
            try:
                hits = int(await self._redis.get("chatbi:stats:cache_hits") or 0)
                misses = int(await self._redis.get("chatbi:stats:cache_misses") or 0)
            except Exception:
                pass
        else:
            hits = self._mem_stats["cache_hits"]
            misses = self._mem_stats["cache_misses"]
        total = hits + misses
        hit_rate = round(hits * 100.0 / total, 2) if total > 0 else 0.0
        return {
            "redis_connected": self.is_redis_active,
            "cache_hits": hits,
            "cache_misses": misses,
            "cache_hit_rate_pct": hit_rate,
        }

    # -------------------- 3. 分钟级 API 限流器 --------------------

    async def check_rate_limit(self, client_id: str) -> Tuple[bool, int]:
        """
        基于 Redis 固定时间窗计数器的分钟级限流器
        返回: (是否放行, 当前窗口已请求次数)
        """
        limit = self.settings.rate_limit_per_minute
        minute_bucket = int(time.time() // 60)
        key = f"chatbi:ratelimit:{client_id}:{minute_bucket}"
        if self.is_redis_active:
            try:
                cnt = await self._redis.incr(key)
                if cnt == 1:
                    await self._redis.expire(key, 65)
                return cnt <= limit, cnt
            except Exception:
                pass
        return True, 1


_redis_singleton: Optional[RedisStateManager] = None


def get_redis_manager() -> RedisStateManager:
    global _redis_singleton
    if _redis_singleton is None:
        _redis_singleton = RedisStateManager()
    return _redis_singleton
