# -*- coding: utf-8 -*-
"""
统一异步大模型客户端封装 (OpenAI 兼容协议，原生适配 DeepSeek-V3)
特性：
1. 支持结构化 JSON 输出 (Structured Output) 与严格 Pydantic 校验 + Markdown 代码块容错清洗
2. 支持异步流式 Token 输出 (Streaming)
3. 内置精细化 Token 消耗与耗时统计，便于线上可观测性与评测集成本分析
"""

import json
import re
import time
from typing import Any, AsyncGenerator, Dict, List, Optional, Tuple, Type, TypeVar

import httpx
from openai import AsyncOpenAI
from pydantic import BaseModel

from app.core.config import get_settings

T = TypeVar("T", bound=BaseModel)


class LLMUsageTracker:
    """单次请求维度的 Token 与耗时追踪器"""

    def __init__(self) -> None:
        self.prompt_tokens: int = 0
        self.completion_tokens: int = 0
        self.total_tokens: int = 0
        self.llm_calls: int = 0
        self.total_llm_ms: float = 0.0

    def record(self, prompt_tokens: int, completion_tokens: int, elapsed_ms: float) -> None:
        self.prompt_tokens += prompt_tokens
        self.completion_tokens += completion_tokens
        self.total_tokens += prompt_tokens + completion_tokens
        self.llm_calls += 1
        self.total_llm_ms += elapsed_ms

    def to_dict(self) -> Dict[str, Any]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "llm_calls": self.llm_calls,
            "total_llm_ms": round(self.total_llm_ms, 1),
        }


def _extract_json_str(raw_text: str) -> str:
    """从大模型可能包裹的 Markdown 代码块中稳健抽取合法 JSON 字符串"""
    text = raw_text.strip()
    # 优先匹配 ```json ... ``` 或 ``` ... ```
    fenced = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", text)
    if fenced:
        return fenced.group(1).strip()
    # 回退：截取最外层花括号
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return text[start : end + 1]
    return text


class AsyncLLMClient:
    """异步 LLM 客户端封装"""

    def __init__(self) -> None:
        self.settings = get_settings()
        if not self.settings.llm_api_key or self.settings.llm_api_key == "your_deepseek_api_key_here":
            self._client: Optional[AsyncOpenAI] = None
        else:
            self._client = AsyncOpenAI(
                api_key=self.settings.llm_api_key,
                base_url=self.settings.llm_base_url,
                timeout=self.settings.llm_timeout,
                http_client=httpx.AsyncClient(
                    trust_env=self.settings.llm_trust_env,
                    timeout=self.settings.llm_timeout,
                ),
            )

    def _ensure_client(self) -> AsyncOpenAI:
        if self._client is None:
            raise RuntimeError(
                "尚未配置有效的 LLM_API_KEY！请在项目根目录 .env 文件中填入您的 DeepSeek API Key。"
            )
        return self._client

    async def chat_json(
        self,
        messages: List[Dict[str, str]],
        response_model: Type[T],
        tracker: Optional[LLMUsageTracker] = None,
        temperature: Optional[float] = None,
    ) -> T:
        """
        调用大模型并返回严格通过 Pydantic 校验的结构化对象
        使用 response_format={"type": "json_object"} 结合 schema 指令保障 99%+ 解析成功率
        """
        client = self._ensure_client()
        temp = self.settings.llm_temperature if temperature is None else temperature

        t0 = time.perf_counter()
        resp = await client.chat.completions.create(
            model=self.settings.llm_model,
            messages=messages,
            temperature=temp,
            response_format={"type": "json_object"},
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        if tracker and resp.usage:
            tracker.record(
                resp.usage.prompt_tokens or 0,
                resp.usage.completion_tokens or 0,
                elapsed_ms,
            )

        content = resp.choices[0].message.content or "{}"
        cleaned = _extract_json_str(content)
        data = json.loads(cleaned)
        return response_model.model_validate(data)

    async def chat_text(
        self,
        messages: List[Dict[str, str]],
        tracker: Optional[LLMUsageTracker] = None,
        temperature: float = 0.2,
    ) -> str:
        """非流式文本生成"""
        client = self._ensure_client()
        t0 = time.perf_counter()
        resp = await client.chat.completions.create(
            model=self.settings.llm_model,
            messages=messages,
            temperature=temperature,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if tracker and resp.usage:
            tracker.record(
                resp.usage.prompt_tokens or 0,
                resp.usage.completion_tokens or 0,
                elapsed_ms,
            )
        return (resp.choices[0].message.content or "").strip()

    async def stream_text(
        self,
        messages: List[Dict[str, str]],
        tracker: Optional[LLMUsageTracker] = None,
        temperature: float = 0.2,
    ) -> AsyncGenerator[str, None]:
        """异步流式 Token 输出，用于 SSE 实时打字机呈现"""
        client = self._ensure_client()
        t0 = time.perf_counter()
        stream = await client.chat.completions.create(
            model=self.settings.llm_model,
            messages=messages,
            temperature=temperature,
            stream=True,
            stream_options={"include_usage": True},
        )
        async for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content
            if tracker and getattr(chunk, "usage", None):
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                tracker.record(
                    chunk.usage.prompt_tokens or 0,
                    chunk.usage.completion_tokens or 0,
                    elapsed_ms,
                )


_llm_singleton: Optional[AsyncLLMClient] = None


def get_llm_client() -> AsyncLLMClient:
    """获取全局异步 LLM 客户端"""
    global _llm_singleton
    if _llm_singleton is None:
        _llm_singleton = AsyncLLMClient()
    return _llm_singleton
