# -*- coding: utf-8 -*-
"""
FastAPI + Redis 异步并发压测脚本 (Load & Cache Performance Test)
用于量化验证 Redis 查询缓存在高并发场景下的 P50/P95 延迟优化与 QPS 吞吐收益
前提：已启动后端 uvicorn app.main:app --host 127.0.0.1 --port 8000
"""

import argparse
import asyncio
import time
from typing import List, Tuple

import httpx
import numpy as np

SAMPLE_QUERIES = [
    "统计2026年每个月的GMV和净营收",
    "各一级品类的净销售额、毛利和毛利率分别是多少？按毛利降序排列",
    "计算各营销活动的净营收、预算和活动ROI",
    "新客首单满减弹窗改版实验（EXP_2026_02）效果怎么样，可以全量上线吗？",
    "分析各获客渠道的注册用户数、付费转化率和人均净营收LTV",
]


async def _send_one(client: httpx.AsyncClient, url: str, query: str, idx: int, use_cache: bool) -> Tuple[bool, float, bool]:
    t0 = time.perf_counter()
    try:
        resp = await client.post(
            url,
            json={"session_id": f"loadtest_{idx}_{int(time.time()*1000)}", "query": query, "use_cache": use_cache},
            timeout=90.0,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if resp.status_code == 200:
            data = resp.json()
            return True, elapsed_ms, bool(data.get("cache_hit", False))
        return False, elapsed_ms, False
    except Exception:
        return False, (time.perf_counter() - t0) * 1000.0, False


async def run_load_test(base_url: str, concurrency: int, total_requests: int):
    endpoint = f"{base_url.rstrip('/')}/api/chat"
    async with httpx.AsyncClient(trust_env=False) as client:
        print("1) 正在预热 5 条热点查询写入 Redis 缓存（冷启动基线采样）...")
        cold_latencies = []
        for i, q in enumerate(SAMPLE_QUERIES):
            ok, ms, hit = await _send_one(client, endpoint, q, i, use_cache=True)
            print(f"   冷启动 #{i+1}: ok={ok}, cache_hit={hit}, latency={ms:.1f} ms")
            if ok and not hit:
                cold_latencies.append(ms)

        print(f"\n2) 开始热点混合并发压测（并发数={concurrency}, 总请求数={total_requests}）...")
        sem = asyncio.Semaphore(concurrency)

        async def bounded_call(req_idx: int):
            async with sem:
                q = SAMPLE_QUERIES[req_idx % len(SAMPLE_QUERIES)]
                return await _send_one(client, endpoint, q, req_idx + 100, use_cache=True)

        t_start = time.perf_counter()
        results = await asyncio.gather(*[bounded_call(i) for i in range(total_requests)])
        total_sec = time.perf_counter() - t_start

        ok_latencies = [ms for ok, ms, _ in results if ok]
        cache_hits = sum(1 for ok, _, hit in results if ok and hit)
        success_cnt = len(ok_latencies)
        qps = success_cnt / total_sec if total_sec > 0 else 0.0

        print("\n==================== 压测结果汇总 ====================")
        if cold_latencies:
            print(f"• 冷启动（走 LLM+DB）平均延迟 : {np.mean(cold_latencies):.1f} ms")
        print(f"• 并发请求成功率              : {success_cnt}/{total_requests} ({success_cnt*100.0/total_requests:.1f}%)")
        print(f"• Redis 缓存命中率            : {cache_hits}/{success_cnt} ({cache_hits*100.0/max(success_cnt,1):.1f}%)")
        print(f"• 缓存态吞吐量 (QPS)          : {qps:.2f} req/s")
        if ok_latencies:
            print(f"• 缓存态 P50 延迟             : {np.percentile(ok_latencies, 50):.1f} ms")
            print(f"• 缓存态 P95 延迟             : {np.percentile(ok_latencies, 95):.1f} ms")
            print(f"• 缓存态 P99 延迟             : {np.percentile(ok_latencies, 99):.1f} ms")
        print("======================================================")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ChatBI-Agent FastAPI + Redis 并发压测工具")
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--concurrency", type=int, default=10)
    parser.add_argument("--requests", type=int, default=50)
    args = parser.parse_args()
    asyncio.run(run_load_test(args.url, args.concurrency, args.requests))
