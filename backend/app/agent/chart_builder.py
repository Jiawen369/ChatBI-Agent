# -*- coding: utf-8 -*-
"""
确定性 ECharts 可视化规格生成器
将 SQL 查询结果与 LLM 推荐的图表元数据转换为前端 ECharts 可直接渲染的 Option JSON
"""

from typing import Any, Dict, List, Optional


def _is_numeric(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool)


def build_echarts_option(
    sql_result: Optional[Dict[str, Any]],
    chart_hint: Optional[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    """
    根据查询结果集自动构建稳健的 ECharts Option。
    若结果为空、单值 KPI 或无法映射维度/指标列，则返回 None（前端展示 KPI 卡片或数据表格）。
    """
    if not sql_result or not sql_result.get("rows"):
        return None

    rows: List[Dict[str, Any]] = sql_result["rows"]
    columns: List[str] = sql_result["columns"]
    if len(rows) < 2 or len(columns) < 2:
        return None

    hint = chart_hint or {}
    chart_type = hint.get("chart_type", "bar")
    if chart_type in ("table", "kpi"):
        return None

    title = hint.get("chart_title") or "业务数据可视化"
    x_col = hint.get("x_col")
    y_cols = [c for c in (hint.get("y_cols") or []) if c in columns]

    # 容错：若 LLM 指定的 x_col 不在返回列中，自动选用第一个非数值列或首列
    if not x_col or x_col not in columns:
        non_num_cols = [c for c in columns if not _is_numeric(rows[0].get(c))]
        x_col = non_num_cols[0] if non_num_cols else columns[0]

    # 容错：若 LLM 未指定有效 y_cols，自动选取前 2 个数值列
    if not y_cols:
        y_cols = [c for c in columns if c != x_col and _is_numeric(rows[0].get(c))][:2]
    if not y_cols:
        return None

    # 截断最多展示 30 个类目，防止前端图表拥挤
    plot_rows = rows[:30]
    x_data = [str(r.get(x_col, "")) for r in plot_rows]

    palette = ["#2563EB", "#10B981", "#F59E0B", "#8B5CF6", "#EF4444", "#06B6D4"]

    if chart_type == "pie":
        y_col = y_cols[0]
        pie_data = [
            {"name": str(r.get(x_col, "")), "value": r.get(y_col, 0)}
            for r in plot_rows
            if _is_numeric(r.get(y_col))
        ]
        if not pie_data:
            return None
        return {
            "title": {"text": title, "left": "center"},
            "tooltip": {"trigger": "item", "formatter": "{b}: {c} ({d}%)"},
            "legend": {"bottom": 0, "type": "scroll"},
            "color": palette,
            "series": [
                {
                    "name": y_col,
                    "type": "pie",
                    "radius": ["38%", "68%"],
                    "data": pie_data,
                    "label": {"formatter": "{b}: {d}%"},
                }
            ],
        }

    if chart_type == "funnel":
        y_col = y_cols[0]
        funnel_data = [
            {"name": str(r.get(x_col, "")), "value": r.get(y_col, 0)}
            for r in plot_rows
            if _is_numeric(r.get(y_col))
        ]
        if not funnel_data:
            return None
        return {
            "title": {"text": title, "left": "center"},
            "tooltip": {"trigger": "item", "formatter": "{b}: {c}"},
            "legend": {"bottom": 0},
            "color": palette,
            "series": [
                {
                    "name": y_col,
                    "type": "funnel",
                    "left": "12%",
                    "width": "76%",
                    "sort": "descending",
                    "data": funnel_data,
                }
            ],
        }

    # 默认：折线图 (line) 或柱状图 (bar)，最多展示 3 个数值序列
    series_type = "line" if chart_type == "line" else "bar"
    series = []
    for idx, y_col in enumerate(y_cols[:3]):
        vals = [r.get(y_col) if _is_numeric(r.get(y_col)) else 0 for r in plot_rows]
        s_item: Dict[str, Any] = {
            "name": y_col,
            "type": series_type,
            "data": vals,
            "itemStyle": {"color": palette[idx % len(palette)]},
        }
        if series_type == "line":
            s_item["smooth"] = True
            s_item["symbolSize"] = 6
        else:
            s_item["barMaxWidth"] = 36
        series.append(s_item)

    return {
        "title": {"text": title, "left": "center"},
        "tooltip": {"trigger": "axis"},
        "legend": {"bottom": 0, "type": "scroll"},
        "grid": {"left": "4%", "right": "4%", "bottom": "14%", "top": "18%", "containLabel": True},
        "xAxis": {
            "type": "category",
            "data": x_data,
            "axisLabel": {"rotate": 25 if len(x_data) > 7 else 0},
        },
        "yAxis": {"type": "value"},
        "series": series,
    }
