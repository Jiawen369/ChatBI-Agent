# -*- coding: utf-8 -*-
"""
ChatBI-Agent 核心引擎单元自检测试（不消耗 LLM Token）
验证范围：
1. 混合检索 Schema Linking + 指标口径 RAG + 外键拓扑补全
2. sqlglot AST 只读安全护栏（拦截注入/写操作 + LIMIT 注入）
3. 数据库直连 4 个 A/B 实验确定性统计诊断（长尾非参 / SRM 熔断下钻 / 异方差 Welch / 无显著）
4. 本地异步 Redis 会话记忆、查询缓存与限流
"""

import asyncio
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from app.agent.ab_engine import run_ab_experiment_diagnostic
from app.agent.sql_guard import validate_and_harden_sql
from app.db.redis_store import get_redis_manager
from app.rag.schema_rag import get_schema_rag


def test_rag():
    print("=== 1. 测试混合检索 Schema RAG ===")
    rag = get_schema_rag()
    cases = [
        ("2026年各品类的毛利率和净销售额", {"fact_orders", "fact_order_items", "dim_products"}),
        ("各营销活动的投入产出比ROI", {"dim_campaigns", "fact_orders"}),
        ("新客弹窗实验有没有SRM分流异常", {"ab_experiments", "ab_assignments", "ab_user_metrics"}),
    ]
    for q, must_tables in cases:
        ctx = rag.retrieve_context(q)
        tables = set(ctx["table_names"])
        top_m = ctx["metrics"][0]["metric_name"] if ctx["metrics"] else "无"
        assert must_tables.issubset(tables), f"召回漏表: 期望包含 {must_tables}, 实际 {tables}"
        print(f"  [PASS] Q='{q}' -> tables={ctx['table_names']}, top_metric='{top_m}', mode={ctx['encoder_mode']}")


def test_sql_guard():
    print("\n=== 2. 测试 SQL AST 安全护栏 ===")
    safe_cases = [
        "SELECT * FROM fact_orders WHERE order_status = 'paid'",
        "WITH t AS (SELECT user_id FROM dim_users) SELECT * FROM t",
    ]
    for s in safe_cases:
        g = validate_and_harden_sql(s, dialect="sqlite")
        assert g.is_safe and g.limit_injected, f"合法查询校验异常: {g}"
        print(f"  [PASS] 放行并注入LIMIT -> {g.safe_sql}")

    unsafe_cases = [
        "SELECT 1; DROP TABLE dim_users;",
        "DELETE FROM fact_orders WHERE order_id = 1",
        "UPDATE dim_users SET vip_level = 'Platinum'",
        "PRAGMA table_info(dim_users)",
    ]
    for s in unsafe_cases:
        g = validate_and_harden_sql(s, dialect="sqlite")
        assert not g.is_safe, f"危险语句未被拦截: {s}"
        print(f"  [PASS] 成功拦截危险SQL -> {g.error_message}")


def test_ab_engine():
    print("\n=== 3. 测试 4 个在线 A/B 实验确定性诊断 ===")
    r1 = run_ab_experiment_diagnostic("EXP_2026_01")
    assert r1["success"] and not r1["aborted_by_srm"]
    assert "Mann-Whitney" in r1["hypothesis_test"]["method"]
    assert r1["hypothesis_test"]["is_statistically_significant"] is True
    print(f"  [PASS] EXP_2026_01: {r1['hypothesis_test']['method']}, lift={r1['metrics_summary']['relative_lift_pct']:+.2f}%, p={r1['hypothesis_test']['p_value']:.2e}")

    r2 = run_ab_experiment_diagnostic("EXP_2026_02")
    assert r2["success"] and r2["aborted_by_srm"] is True
    assert "Android" in (r2["srm_diagnostic"]["root_cause_hint"] or "")
    print(f"  [PASS] EXP_2026_02: SRM 熔断成功! p={r2['srm_diagnostic']['p_value']:.2e}, 根因={r2['srm_diagnostic']['root_cause_hint']}")

    r3 = run_ab_experiment_diagnostic("EXP_2026_03")
    assert r3["success"] and not r3["aborted_by_srm"]
    assert "Welch" in r3["hypothesis_test"]["method"]
    assert r3["hypothesis_test"]["is_statistically_significant"] is True
    print(f"  [PASS] EXP_2026_03: {r3['hypothesis_test']['method']}, lift={r3['metrics_summary']['relative_lift_pct']:+.2f}%, p={r3['hypothesis_test']['p_value']:.2e}")

    r4 = run_ab_experiment_diagnostic("EXP_2026_04")
    assert r4["success"] and not r4["aborted_by_srm"]
    assert r4["hypothesis_test"]["is_statistically_significant"] is False
    print(f"  [PASS] EXP_2026_04: {r4['hypothesis_test']['method']}, lift={r4['metrics_summary']['relative_lift_pct']:+.2f}%, p={r4['hypothesis_test']['p_value']:.4f} (无显著差异)")


async def test_redis():
    print("\n=== 4. 测试真实本地异步 Redis ===")
    rm = get_redis_manager()
    connected = await rm.init()
    print(f"  Redis 连接状态: {connected}")
    await rm.clear_session("unit_test_sess")
    await rm.append_session_turn("unit_test_sess", {"user_query": "2026年各月GMV", "standalone_query": "2026年各月GMV"})
    hist = await rm.get_session_history("unit_test_sess")
    assert len(hist) == 1
    ok, cnt = await rm.check_rate_limit("unit_test_client")
    assert ok and cnt >= 1
    await rm.clear_session("unit_test_sess")
    await rm.close()
    print("  [PASS] Redis 会话记忆、TTL 管理与限流器校验全部通过！")


def test_golden_sql_and_fastapi():
    import json
    from fastapi.testclient import TestClient
    from app.db.database import get_database
    from app.main import app

    print("\n=== 5. 校验 20 条 Golden SQL 与 FastAPI 服务健康状态 ===")
    db = get_database()
    with open(PROJECT_ROOT / "eval" / "golden_dataset.json", "r", encoding="utf-8") as f:
        ds = json.load(f)
    sql_ok = 0
    for item in ds:
        if item["expected_route"] == "sql_analysis":
            res = db.execute_query(item["golden_sql_sqlite"])
            assert res["row_count"] > 0, f"{item['id']} 返回空集"
            sql_ok += 1
    print(f"  [PASS] 全部 {sql_ok} 条 Golden SQL 执行成功且返回有效业务数据！")

    with TestClient(app) as client:
        resp = client.get("/api/system/status")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok" and data["table_count"] == 9
        resp_root = client.get("/")
        assert resp_root.status_code == 200
        print(f"  [PASS] FastAPI /api/system/status 响应正常: db={data['db_dialect']}, redis={data['redis']['redis_connected']}, tables={data['table_count']}")


if __name__ == "__main__":
    test_rag()
    test_sql_guard()
    test_ab_engine()
    asyncio.run(test_redis())
    test_golden_sql_and_fastapi()
    print("\n🎉 所有核心引擎、Golden SQL 与 FastAPI 端到端自检 100% 通过！")
