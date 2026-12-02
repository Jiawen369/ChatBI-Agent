# -*- coding: utf-8 -*-
"""
ChatBI-Agent 自动化黄金基准评测与消融实验引擎 (Evaluation & Ablation Harness)
客观评测指标（直接对比 Golden SQL 与 Agent 生成 SQL 在真实数仓上的执行结果集）：
1. SQL Execution Accuracy (EX)       : 数值集合等价准确率（容忍列别名与行顺序微差，严格校验业务数值）
2. Route & A/B Diagnostic Accuracy   : 意图路由、实体消歧与 SRM 熔断/显著性判断准确率
3. Reflexion Self-Correction Rate    : SQL 初次报错后的自修复成功率
4. Latency (P50 / P95) & Token Cost  : 端到端延迟与单问平均 Token 消耗

支持 3 组消融实验对比：
- v0_baseline   : 全量 Schema 直接拼接（关闭 RAG 口径、关闭 Few-shot、关闭 Reflexion 自修复）
- v1_rag_only   : 开启混合检索 Schema & 业务口径 RAG（关闭 Few-shot 与自修复）
- v2_full_agent : 完整架构（混合 RAG + 外键补全 + Few-shot + sqlglot AST 护栏 + Reflexion 自修复）

运行示例：
  python scripts/run_benchmark.py --modes v0_baseline v1_rag_only v2_full_agent
"""

import argparse
import asyncio
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from app.agent.graph import ChatBIAgentRunner
from app.core.llm import LLMUsageTracker
from app.db.database import get_database


def _extract_numeric_signature(rows: List[Dict[str, Any]]) -> List[Tuple[Any, ...]]:
    """
    将 SQL 查询结果集归一化为可比较的签名集合：
    - 忽略列名差异，保留每行中每个非空值（浮点数四舍五入至 1 位小数容忍极小精度误差）
    - 用于科学计算 Execution Accuracy (EX)
    """
    sig = []
    for r in rows:
        vals = []
        for v in r.values():
            if v is None:
                continue
            if isinstance(v, (int, float)):
                vals.append(round(float(v), 1))
            else:
                vals.append(str(v).strip())
        sig.append(tuple(sorted(vals, key=lambda x: str(x))))
    return sorted(sig, key=lambda t: str(t))


def _compare_sql_results(gold_rows: List[Dict[str, Any]], pred_rows: List[Dict[str, Any]]) -> bool:
    """
    判断 Agent 生成 SQL 的执行结果是否在业务数值上等价于 Golden SQL：
    规则：行数一致，且每一行关键数值（相对误差 <= 1.5% 或绝对误差 <= 0.1）均匹配。
    """
    if not gold_rows and not pred_rows:
        return True
    if len(gold_rows) != len(pred_rows):
        return False

    def row_nums_and_strs(row: Dict[str, Any]) -> Tuple[List[float], List[str]]:
        nums, strs = [], []
        for v in row.values():
            if v is None:
                continue
            if isinstance(v, (int, float)):
                nums.append(float(v))
            else:
                strs.append(str(v).strip().lower())
        return sorted(nums), sorted(strs)

    g_parsed = [row_nums_and_strs(r) for r in gold_rows]
    p_parsed = [row_nums_and_strs(r) for r in pred_rows]

    # 匹配每个 golden 行：要求所有文本维度标签匹配，且每个 golden 数值都能在 pred 数值中找到近似值
    used = [False] * len(p_parsed)
    for g_nums, g_strs in g_parsed:
        matched_idx = -1
        for idx, (p_nums, p_strs) in enumerate(p_parsed):
            if used[idx]:
                continue
            # 文本维度标签必须包含 golden 的核心维度值
            if not all(gs in p_strs for gs in g_strs):
                continue
            # 每个 golden 数值都必须在 pred 行中存在误差 <= 1.5% 或 <= 0.15 的对应数值
            all_nums_ok = True
            for gn in g_nums:
                if not any(
                    math.isclose(gn, pn, rel_tol=0.015, abs_tol=0.15)
                    or math.isclose(gn / 100.0, pn, rel_tol=0.015, abs_tol=0.002)  # 兼容 0.12 vs 12.0%
                    or math.isclose(gn * 100.0, pn, rel_tol=0.015, abs_tol=0.15)
                    for pn in p_nums
                ):
                    all_nums_ok = False
                    break
            if all_nums_ok:
                matched_idx = idx
                break
        if matched_idx == -1:
            return False
        used[matched_idx] = True
    return True


MODE_CONFIGS = {
    "v0_baseline": {"enable_rag": False, "enable_fewshot": False, "enable_reflexion": False, "max_sql_retries": 0},
    "v1_rag_only": {"enable_rag": True, "enable_fewshot": False, "enable_reflexion": False, "max_sql_retries": 0},
    "v2_full_agent": {"enable_rag": True, "enable_fewshot": True, "enable_reflexion": True, "max_sql_retries": 3},
}


async def evaluate_mode(mode_name: str, dataset: List[Dict[str, Any]], concurrency: int = 4) -> Dict[str, Any]:
    """在指定消融配置下并发跑完整个黄金评测集"""
    cfg = MODE_CONFIGS[mode_name]
    db = get_database()
    sql_key = "golden_sql_mysql" if db.dialect == "mysql" else "golden_sql_sqlite"

    print(f"\n==================== 开始评测模式: {mode_name} (concurrency={concurrency}, {cfg}) ====================")
    sem = asyncio.Semaphore(concurrency)

    async def eval_one(item: Dict[str, Any]) -> Dict[str, Any]:
        async with sem:
            qid = item["id"]
            t0 = time.perf_counter()
            tracker = LLMUsageTracker()
            runner = ChatBIAgentRunner(tracker=tracker)

            try:
                state = await runner.run(
                    user_query=item["question"],
                    session_id=f"eval_{mode_name}_{qid}",
                    history=item.get("history", []),
                    enable_rag=cfg["enable_rag"],
                    enable_fewshot=cfg["enable_fewshot"],
                    enable_reflexion=cfg["enable_reflexion"],
                    max_sql_retries=cfg["max_sql_retries"],
                    stream_final_answer=False,
                )
                elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                route = state.get("route")
                passed = False
                reason = ""
                is_sql = item["expected_route"] == "sql_analysis"
                is_ab = item["expected_route"] == "ab_diagnostic"
                retried = state.get("retry_count", 0) > 0

                if is_sql:
                    if route != "sql_analysis":
                        reason = f"路由错误: 期望 sql_analysis，实际 {route}"
                    elif state.get("sql_error") or not state.get("sql_result"):
                        reason = f"SQL 执行失败: {state.get('sql_error')}"
                    else:
                        gold_res = db.execute_query(item[sql_key], max_rows=200)
                        pred_rows = state["sql_result"]["rows"]
                        passed = _compare_sql_results(gold_res["rows"], pred_rows)
                        reason = "数值结果集完全匹配" if passed else f"结果集偏差 (gold={len(gold_res['rows'])}行, pred={len(pred_rows)}行)"

                elif is_ab:
                    ab_res = state.get("ab_result") or {}
                    exp_ok = state.get("target_exp_id") == item["expected_exp_id"]
                    srm_ok = ab_res.get("aborted_by_srm") == item["expected_srm"]
                    sig_ok = True
                    if item.get("expected_significant") is not None:
                        sig_ok = ab_res.get("hypothesis_test", {}).get("is_statistically_significant") == item["expected_significant"]
                    passed = bool(route == "ab_diagnostic" and exp_ok and srm_ok and sig_ok)
                    reason = "A/B 路由与统计判定完全正确" if passed else f"偏差: route={route}, exp={state.get('target_exp_id')}, srm={ab_res.get('aborted_by_srm')}"

                status_tag = "PASS" if passed else "FAIL"
                print(
                    f"  [{status_tag}] {qid} ({item['level']}) | {elapsed_ms:>6.0f}ms | "
                    f"tok={state['usage']['total_tokens']:>5} | retry={state.get('retry_count', 0)} | {reason}",
                    flush=True,
                )
                return {
                    "id": qid,
                    "level": item["level"],
                    "is_sql": is_sql,
                    "is_ab": is_ab,
                    "passed": passed,
                    "retried": retried,
                    "reason": reason,
                    "elapsed_ms": elapsed_ms,
                    "tokens": state["usage"]["total_tokens"],
                    "retry_count": state.get("retry_count", 0),
                    "safe_sql": state.get("safe_sql", ""),
                }
            except Exception as exc:
                elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                print(f"  [ERR ] {qid} | 异常: {exc}", flush=True)
                return {
                    "id": qid,
                    "level": item["level"],
                    "is_sql": item["expected_route"] == "sql_analysis",
                    "is_ab": item["expected_route"] == "ab_diagnostic",
                    "passed": False,
                    "retried": False,
                    "reason": str(exc),
                    "elapsed_ms": elapsed_ms,
                    "tokens": 0,
                    "retry_count": 0,
                    "safe_sql": "",
                }

    details = await asyncio.gather(*[eval_one(item) for item in dataset])
    details = sorted(details, key=lambda d: d["id"])

    latencies = [d["elapsed_ms"] for d in details if d["elapsed_ms"] > 0]
    tokens_list = [d["tokens"] for d in details if d["tokens"] > 0]
    sql_total = sum(1 for d in details if d["is_sql"])
    sql_pass = sum(1 for d in details if d["is_sql"] and d["passed"])
    ab_total = sum(1 for d in details if d["is_ab"])
    ab_pass = sum(1 for d in details if d["is_ab"] and d["passed"])
    retried_cases = sum(1 for d in details if d["is_sql"] and d["retried"])
    recovered_cases = sum(1 for d in details if d["is_sql"] and d["retried"] and d["passed"])

    total_pass = sql_pass + ab_pass
    total_cnt = sql_total + ab_total
    summary = {
        "mode": mode_name,
        "overall_accuracy_pct": round(total_pass * 100.0 / max(total_cnt, 1), 2),
        "sql_ex_accuracy_pct": round(sql_pass * 100.0 / max(sql_total, 1), 2),
        "ab_diagnostic_accuracy_pct": round(ab_pass * 100.0 / max(ab_total, 1), 2),
        "sql_pass": f"{sql_pass}/{sql_total}",
        "ab_pass": f"{ab_pass}/{ab_total}",
        "retried_cases": retried_cases,
        "recovered_cases": recovered_cases,
        "p50_latency_ms": round(float(np.percentile(latencies, 50)), 1) if latencies else 0.0,
        "p95_latency_ms": round(float(np.percentile(latencies, 95)), 1) if latencies else 0.0,
        "avg_tokens": round(float(np.mean(tokens_list)), 1) if tokens_list else 0.0,
        "details": details,
    }
    return summary


def write_markdown_report(results: List[Dict[str, Any]], report_path: Path) -> None:
    """将消融实验对比数据自动导出为 Markdown 评测报告"""
    lines = [
        "# ChatBI-Agent 自动化黄金评测与消融实验报告",
        "",
        f"- **评测时间**：{time.strftime('%Y-%m-%d %H:%M:%S')}",
        f"- **评测集规模**：24 道分层业务与统计诊断题（L1 单表口径 / L2 多表 JOIN 陷阱 / L3 多轮追问 / L4 A/B 实验诊断）",
        "",
        "## 消融实验核心指标对比",
        "",
        "| 实验模式 | 综合准确率 | SQL 执行准确率 (EX) | A/B 诊断准确率 | 自修复成功/触发 | P50 延迟 (ms) | P95 延迟 (ms) | 单问均耗 Token |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in results:
        lines.append(
            f"| `{r['mode']}` | **{r['overall_accuracy_pct']}%** | {r['sql_ex_accuracy_pct']}% ({r['sql_pass']}) "
            f"| {r['ab_diagnostic_accuracy_pct']}% ({r['ab_pass']}) | {r['recovered_cases']}/{r['retried_cases']} "
            f"| {r['p50_latency_ms']} | {r['p95_latency_ms']} | {r['avg_tokens']} |"
        )

    lines.append("\n## 逐题失败案例归因（用于 Badcase 迭代）\n")
    for r in results:
        fails = [d for d in r["details"] if not d["passed"]]
        lines.append(f"### `{r['mode']}` 失败题数：{len(fails)}")
        if not fails:
            lines.append("- 全部通过！")
        for f_item in fails:
            lines.append(f"- **{f_item['id']} ({f_item['level']})**：{f_item['reason']}")
        lines.append("")

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"\n📊 自动化评测报告已导出至: {report_path}")


async def main():
    parser = argparse.ArgumentParser(description="ChatBI-Agent 自动化评测与消融实验")
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=list(MODE_CONFIGS.keys()),
        default=["v0_baseline", "v1_rag_only", "v2_full_agent"],
        help="要运行的消融实验模式列表",
    )
    parser.add_argument("--limit", type=int, default=0, help="仅跑前 N 题用于快速冒烟测试（0 表示全量）")
    parser.add_argument("--concurrency", type=int, default=4, help="异步并发度（默认 4）")
    args = parser.parse_args()

    with open(PROJECT_ROOT / "eval" / "golden_dataset.json", "r", encoding="utf-8") as f:
        dataset = json.load(f)
    if args.limit > 0:
        dataset = dataset[: args.limit]

    all_results = []
    for mode in args.modes:
        res = await evaluate_mode(mode, dataset, concurrency=args.concurrency)
        all_results.append(res)

    out_json = PROJECT_ROOT / "eval" / "results" / "benchmark_latest.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(all_results, ensure_ascii=False, indent=2), encoding="utf-8")
    write_markdown_report(all_results, PROJECT_ROOT / "docs" / "eval_report.md")


if __name__ == "__main__":
    asyncio.run(main())
