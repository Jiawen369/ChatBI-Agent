# -*- coding: utf-8 -*-
"""
确定性 A/B 实验统计诊断引擎工具 (Deterministic Statistical Diagnostic Tool)
秉持“LLM 负责认知规划与解读，SciPy/NumPy 负责确定性数值计算”零幻觉原则：
1. SRM 样本比例失衡卡方门禁（p < 0.01 直接熔断，并自动按 device_os 下钻定位崩溃端！）
2. 分布特征检验（D'Agostino-Pearson 正态性检验 + Levene 方差齐性检验）
3. 自适应假设检验路由（二值转化率 Z 检验 / Student's t / Welch's t / Mann-Whitney U）
4. Bootstrap (B=2000) 向量化经验置信区间交叉验证 + Cohen's d 效应量度量
5. 自动生成前端可直接渲染的 ECharts 图表规格
"""

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from scipy import stats

from app.db.database import get_database


def _is_binary_metric(arr: np.ndarray) -> bool:
    """判定指标是否为 0/1 转化率类二值指标"""
    unique_vals = np.unique(arr)
    return len(unique_vals) <= 2 and set(unique_vals.tolist()).issubset({0.0, 1.0})


def _check_srm_and_os_drilldown(
    assign_df: pd.DataFrame,
    target_ratio: tuple,
    alpha: float = 0.01,
) -> Dict[str, Any]:
    """执行 SRM 拟合优度卡方检验，若异常则自动按设备系统 (iOS/Android) 下钻归因"""
    n_c = int((assign_df["group_name"] == "control").sum())
    n_t = int((assign_df["group_name"] == "treatment").sum())
    total = n_c + n_t

    exp_c = total * target_ratio[0]
    exp_t = total * target_ratio[1]
    chi2_stat, p_val = stats.chisquare(f_obs=[n_c, n_t], f_exp=[exp_c, exp_t])
    is_srm = bool(p_val < alpha)

    # 分设备系统下钻诊断（定位是 iOS 还是 Android 端出现崩溃/掉量，按异常偏离幅度降序汇总）
    os_breakdown = []
    abnormal_hints = []
    if "device_os" in assign_df.columns and not assign_df.empty:
        for os_name, sub_df in assign_df.groupby("device_os"):
            sub_c = int((sub_df["group_name"] == "control").sum())
            sub_t = int((sub_df["group_name"] == "treatment").sum())
            sub_tot = sub_c + sub_t
            if sub_tot > 0:
                _, sub_p = stats.chisquare(
                    f_obs=[sub_c, sub_t],
                    f_exp=[sub_tot * target_ratio[0], sub_tot * target_ratio[1]],
                )
                diff_pct = round((sub_t - sub_c) * 100.0 / max(sub_c, 1), 2)
                os_breakdown.append({
                    "device_os": str(os_name),
                    "control": sub_c,
                    "treatment": sub_t,
                    "treatment_vs_control_pct": diff_pct,
                    "p_value": round(float(sub_p), 6),
                    "is_abnormal": bool(sub_p < alpha),
                })
                if sub_p < alpha and abs(diff_pct) > 5:
                    abnormal_hints.append(
                        (abs(diff_pct), f"{os_name} 端实验组样本较对照组异常偏移 {diff_pct:+.1f}% (p={sub_p:.2e})")
                    )

    abnormal_hints.sort(key=lambda x: x[0], reverse=True)
    suspected_os = "；".join([h[1] for h in abnormal_hints]) if abnormal_hints else None

    return {
        "n_control": n_c,
        "n_treatment": n_t,
        "total_samples": total,
        "target_ratio": list(target_ratio),
        "actual_ratio": [round(n_c / total, 4), round(n_t / total, 4)] if total else [0, 0],
        "chi2_stat": round(float(chi2_stat), 4),
        "p_value": float(p_val),
        "alpha": alpha,
        "is_srm_detected": is_srm,
        "os_breakdown": os_breakdown,
        "root_cause_hint": suspected_os,
    }


def _bootstrap_mean_diff_ci(
    c_arr: np.ndarray,
    t_arr: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, Any]:
    """向量化 Bootstrap 均值差 95% 经验置信区间"""
    rng = np.random.default_rng(seed)
    n_c, n_t = len(c_arr), len(t_arr)
    # 分块避免大样本内存峰值
    diffs = np.empty(n_boot, dtype=np.float64)
    batch = 250
    for i in range(0, n_boot, batch):
        b = min(batch, n_boot - i)
        idx_c = rng.integers(0, n_c, size=(b, n_c))
        idx_t = rng.integers(0, n_t, size=(b, n_t))
        diffs[i : i + b] = t_arr[idx_t].mean(axis=1) - c_arr[idx_c].mean(axis=1)
    ci_low, ci_high = np.percentile(diffs, [2.5, 97.5])
    return {
        "n_iterations": n_boot,
        "ci_95_lower": round(float(ci_low), 4),
        "ci_95_upper": round(float(ci_high), 4),
        "excludes_zero": bool((ci_low > 0) or (ci_high < 0)),
    }


def run_ab_experiment_diagnostic(exp_id: str, alpha: float = 0.05) -> Dict[str, Any]:
    """
    供 Agent 通过 Tool Calling 调用的企业级 A/B 实验全链路统计诊断入口
    """
    db = get_database()
    exp_meta, assign_rows, metric_rows = db.fetch_ab_experiment_data(exp_id)
    if not exp_meta:
        all_exps = db.list_ab_experiments()
        return {
            "success": False,
            "error": f"未找到实验 ID `{exp_id}`。",
            "available_experiments": all_exps,
        }

    assign_df = pd.DataFrame(assign_rows)
    metric_df = pd.DataFrame(metric_rows)

    target_ratio = (
        float(exp_meta.get("target_control_ratio", 0.5)),
        float(exp_meta.get("target_treatment_ratio", 0.5)),
    )

    # 1. SRM 守门员检验 + 设备端下钻归因
    srm_res = _check_srm_and_os_drilldown(assign_df, target_ratio=target_ratio, alpha=0.01)

    # 若触发 SRM 严重异常，熔断阻断后续均值推断，并返回分端分流对比图
    if srm_res["is_srm_detected"]:
        os_cats = [x["device_os"] for x in srm_res["os_breakdown"]]
        chart_spec = {
            "title": {"text": f"{exp_id} 分设备端入组流量校验（SRM 异常拦截）", "left": "center"},
            "tooltip": {"trigger": "axis"},
            "legend": {"bottom": 0},
            "xAxis": {"type": "category", "data": os_cats or ["全量"]},
            "yAxis": {"type": "value", "name": "入组人数"},
            "series": [
                {
                    "name": "对照组 (Control)",
                    "type": "bar",
                    "data": [x["control"] for x in srm_res["os_breakdown"]] or [srm_res["n_control"]],
                    "itemStyle": {"color": "#3B82F6"},
                },
                {
                    "name": "实验组 (Treatment)",
                    "type": "bar",
                    "data": [x["treatment"] for x in srm_res["os_breakdown"]] or [srm_res["n_treatment"]],
                    "itemStyle": {"color": "#EF4444"},
                },
            ],
        }
        return {
            "success": True,
            "aborted_by_srm": True,
            "experiment": exp_meta,
            "srm_diagnostic": srm_res,
            "decision": "🚨 阻断上线：检测到严重样本比例失衡 (SRM)，严禁直接解读指标均值差（防辛普森悖论）。",
            "chart_spec": chart_spec,
        }

    # 2. 提取对照组与实验组指标样本
    c_arr = metric_df[metric_df["group_name"] == "control"]["metric_value"].dropna().to_numpy(dtype=np.float64)
    t_arr = metric_df[metric_df["group_name"] == "treatment"]["metric_value"].dropna().to_numpy(dtype=np.float64)

    mean_c, mean_t = float(c_arr.mean()), float(t_arr.mean())
    std_c, std_t = float(c_arr.std(ddof=1)), float(t_arr.std(ddof=1))
    median_c, median_t = float(np.median(c_arr)), float(np.median(t_arr))
    abs_diff = mean_t - mean_c
    rel_lift_pct = (abs_diff / mean_c * 100.0) if abs(mean_c) > 1e-12 else 0.0

    # 3. 分布特征检验与自适应假设检验路由
    is_binary = _is_binary_metric(np.concatenate([c_arr, t_arr]))
    if is_binary:
        # 二值转化率指标：双样本比例 Z 检验
        p_pool = (c_arr.sum() + t_arr.sum()) / (len(c_arr) + len(t_arr))
        se = np.sqrt(p_pool * (1.0 - p_pool) * (1.0 / len(c_arr) + 1.0 / len(t_arr)))
        z_stat = (mean_t - mean_c) / se if se > 0 else 0.0
        p_val = float(2.0 * (1.0 - stats.norm.cdf(abs(z_stat))))
        method_name = "双样本比例 Z 检验 (Two-Proportion Z-test)"
        routing_reason = "观测指标为 0/1 转化率类二值分布，自动路由至双样本比例 Z 检验。"
        dist_diag = {"is_binary": True}
        test_stat = float(z_stat)
    else:
        _, norm_p_c = stats.normaltest(c_arr)
        _, norm_p_t = stats.normaltest(t_arr)
        skew_c, skew_t = float(stats.skew(c_arr)), float(stats.skew(t_arr))
        is_normal_c = bool(norm_p_c >= 0.05 and abs(skew_c) < 1.0)
        is_normal_t = bool(norm_p_t >= 0.05 and abs(skew_t) < 1.0)

        lev_stat, lev_p = stats.levene(c_arr, t_arr)
        is_homoscedastic = bool(lev_p >= 0.05)

        dist_diag = {
            "is_binary": False,
            "control_normal": is_normal_c,
            "control_skewness": round(skew_c, 3),
            "treatment_normal": is_normal_t,
            "treatment_skewness": round(skew_t, 3),
            "levene_stat": round(float(lev_stat), 4),
            "levene_p_value": round(float(lev_p), 6),
            "is_homoscedastic": is_homoscedastic,
        }

        if not (is_normal_c and is_normal_t):
            u_stat, p_val = stats.mannwhitneyu(t_arr, c_arr, alternative="two-sided")
            method_name = "Mann-Whitney U 非参数秩和检验"
            routing_reason = (
                f"样本呈现显著偏态/非正态分布（偏度: 对照={skew_c:.2f}, 实验={skew_t:.2f}），"
                "自动规避参数 t 检验偏误，路由至非参数秩和检验。"
            )
            test_stat = float(u_stat)
        elif not is_homoscedastic:
            w_stat, p_val = stats.ttest_ind(t_arr, c_arr, equal_var=False)
            method_name = "Welch's t 检验（异方差校正）"
            routing_reason = (
                f"样本近似正态但 Levene 检验拒绝方差齐性假设（p={lev_p:.4e} < 0.05，标准差 {std_c:.2f} vs {std_t:.2f}），"
                "自动路由至 Welch's t 检验。"
            )
            test_stat = float(w_stat)
        else:
            t_stat, p_val = stats.ttest_ind(t_arr, c_arr, equal_var=True)
            method_name = "Student's t 检验"
            routing_reason = "样本满足近似正态与方差齐性前提，路由至标准 Student's t 检验。"
            test_stat = float(t_stat)

    # 4. Cohen's d 效应量 + Bootstrap 交叉验证
    pooled_std = np.sqrt(((len(c_arr) - 1) * std_c**2 + (len(t_arr) - 1) * std_t**2) / (len(c_arr) + len(t_arr) - 2))
    cohens_d = (abs_diff / pooled_std) if pooled_std > 1e-12 else 0.0
    abs_d = abs(cohens_d)
    if abs_d < 0.1:
        effect_label = "极微弱效应"
    elif abs_d < 0.2:
        effect_label = "小效应"
    elif abs_d < 0.5:
        effect_label = "中等效应"
    else:
        effect_label = "显著大效应"

    boot_res = _bootstrap_mean_diff_ci(c_arr, t_arr, n_boot=2000)
    is_stat_sig = bool(p_val < alpha)

    if is_stat_sig and abs_diff > 0 and boot_res["excludes_zero"]:
        decision = "✅ 建议全量推全：指标呈现统计显著正向提升，且 Bootstrap 95% 置信区间严格大于 0。"
    elif is_stat_sig and abs_diff < 0:
        decision = "❌ 建议立即回滚：实验组核心指标呈现统计显著负向回撤。"
    else:
        decision = "⚠️ 建议暂缓上线/继续迭代：指标未达统计显著性要求（p >= 0.05 或置信区间跨零），无充分证据支撑全量。"

    # 5. 生成可视化图表规格
    metric_name = exp_meta["primary_metric"]
    chart_spec = {
        "title": {"text": f"{exp_id} 核心指标对比（{metric_name}）", "left": "center"},
        "tooltip": {"trigger": "axis"},
        "legend": {"bottom": 0},
        "xAxis": {"type": "category", "data": ["均值 (Mean)", "中位数 (Median)"]},
        "yAxis": {"type": "value", "name": metric_name},
        "series": [
            {
                "name": f"对照组 (n={len(c_arr)})",
                "type": "bar",
                "data": [round(mean_c, 3), round(median_c, 3)],
                "itemStyle": {"color": "#64748B"},
            },
            {
                "name": f"实验组 (n={len(t_arr)})",
                "type": "bar",
                "data": [round(mean_t, 3), round(median_t, 3)],
                "itemStyle": {"color": "#2563EB"},
            },
        ],
    }

    return {
        "success": True,
        "aborted_by_srm": False,
        "experiment": exp_meta,
        "srm_diagnostic": srm_res,
        "distribution_diagnostic": dist_diag,
        "hypothesis_test": {
            "method": method_name,
            "routing_reason": routing_reason,
            "statistic": round(test_stat, 4),
            "p_value": float(p_val),
            "alpha": alpha,
            "is_statistically_significant": is_stat_sig,
        },
        "metrics_summary": {
            "control_mean": round(mean_c, 4),
            "control_std": round(std_c, 4),
            "control_median": round(median_c, 4),
            "treatment_mean": round(mean_t, 4),
            "treatment_std": round(std_t, 4),
            "treatment_median": round(median_t, 4),
            "absolute_diff": round(abs_diff, 4),
            "relative_lift_pct": round(rel_lift_pct, 2),
            "cohens_d": round(float(cohens_d), 4),
            "effect_interpretation": effect_label,
        },
        "bootstrap_validation": boot_res,
        "decision": decision,
        "chart_spec": chart_spec,
    }
