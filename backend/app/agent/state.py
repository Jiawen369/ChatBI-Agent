# -*- coding: utf-8 -*-
"""
LangGraph 智能体全局状态定义与 Pydantic 结构化输出契约 (Structured Output Schemas)
"""

from typing import Any, Callable, Coroutine, Dict, List, Literal, Optional, TypedDict
from pydantic import BaseModel, Field, field_validator


# ==================== LLM 结构化输出模型 (Pydantic v2) ====================

class IntentRewriteOutput(BaseModel):
    """节点 1 输出：多轮指代消解与任务路由决策"""

    standalone_query: str = Field(
        description="结合历史对话完成指代消解后的独立、完整、无歧义中文分析问题"
    )
    route: Literal["sql_analysis", "ab_diagnostic", "chitchat"] = Field(
        description=(
            "任务路由类型："
            "ab_diagnostic=询问某个具体A/B实验是否显著、能否上线、是否存在SRM分流异常或要求做实验统计诊断；"
            "sql_analysis=一切业务数据查询、指标统计、趋势对比、漏斗、归因、排行或仅列出有哪些实验；"
            "chitchat=纯闲聊、打招呼或完全无关的问题。"
        )
    )
    target_exp_id: Optional[str] = Field(
        default=None,
        description="当 route 为 ab_diagnostic 时，从已知实验列表中匹配出的精确 exp_id（如 EXP_2026_01）；若无法确定则为 null",
    )
    reasoning: str = Field(description="简明说明路由判断与指代消解依据")


class SQLGenerationOutput(BaseModel):
    """节点 3A 输出：Text-to-SQL 与可视化推荐契约"""

    thought: str = Field(
        description="分步推理：1) 确认业务指标口径与过滤条件；2) 确认表连接关系与防重复聚合策略；3) 若是报错重试，说明上一次报错根因及修正方案。"
    )
    sql: str = Field(description="严格符合目标数据库方言的合法只读 SELECT 查询语句")
    chart_type: Literal["bar", "line", "pie", "funnel", "table", "kpi"] = Field(
        default="table",
        description="推荐前端渲染的图表类型，必须严格从以下 6 个值中选择：bar, line, pie, funnel, table, kpi",
    )
    x_col: Optional[str] = Field(default=None, description="图表横轴（维度）对应的 SQL 输出列名")
    y_cols: List[str] = Field(default_factory=list, description="图表纵轴（数值指标）对应的 SQL 输出列名列表")
    chart_title: str = Field(default="数据分析结果", description="简洁准确的中文图表标题")

    @field_validator("chart_type", mode="before")
    @classmethod
    def normalize_chart_type(cls, v: Any) -> str:
        """工程容错：归一化 LLM 结构化输出中偶发的枚举值漂移（如 grouped_bar -> bar, single_value -> kpi）"""
        if not isinstance(v, str):
            return "table"
        val = v.strip().lower()
        if val in ("bar", "line", "pie", "funnel", "table", "kpi"):
            return val
        if "bar" in val or "column" in val or "hist" in val:
            return "bar"
        if "line" in val or "trend" in val or "area" in val:
            return "line"
        if "pie" in val or "donut" in val or "ring" in val:
            return "pie"
        if "funnel" in val:
            return "funnel"
        if any(k in val for k in ("single", "kpi", "card", "number", "metric", "scalar", "stat")):
            return "kpi"
        return "table"


# ==================== LangGraph 状态字典 ====================

EventEmitter = Callable[[str, Dict[str, Any]], Coroutine[Any, Any, None]]


class ChatBIState(TypedDict, total=False):
    """LangGraph 有环工作流共享状态"""

    # 输入参数与会话上下文
    session_id: str
    user_query: str
    history: List[Dict[str, Any]]
    dialect: str

    # 消融实验与工程运行开关
    enable_rag: bool
    enable_fewshot: bool
    enable_reflexion: bool
    max_sql_retries: int
    stream_final_answer: bool

    # 节点 1：意图与重写
    standalone_query: str
    route: str
    target_exp_id: Optional[str]
    intent_reasoning: str

    # 节点 2：混合检索 RAG 上下文
    rag_tables: List[str]
    rag_metrics: List[str]
    rag_encoder_mode: str
    formatted_schema: str
    formatted_metrics: str
    formatted_fewshots: str

    # 节点 3A / 4A：Text-to-SQL + AST 护栏 + Reflexion 自修复
    sql_thought: str
    generated_sql: str
    safe_sql: str
    sql_result: Optional[Dict[str, Any]]
    sql_error: str
    retry_count: int
    sql_trace: List[Dict[str, Any]]
    chart_hint: Dict[str, Any]

    # 节点 3B：确定性 A/B 统计诊断结果
    ab_result: Optional[Dict[str, Any]]

    # 节点 5：最终图表与解读报告
    chart_spec: Optional[Dict[str, Any]]
    final_answer: str
    cache_hit: bool
    trace_steps: List[Dict[str, Any]]
