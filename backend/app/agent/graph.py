# -*- coding: utf-8 -*-
"""
ChatBI-Agent 核心 LangGraph 异步有环多节点状态机 (Async Cyclic Graph)
节点拓扑：
  1. intent_rewrite_node : 结合 Redis 多轮会话记忆完成指代消解 + 意图路由 + A/B 实验实体匹配
  2. schema_rag_node     : BM25 + 稠密向量 + RRF 混合检索 + 外键拓扑补全（Schema + 业务口径 + Few-shot）
  3A. sql_generate_node  : 真实 LLM 结构化输出 SQL（支持带历史错误堆栈的 Reflexion 自修复重写）
  4A. sql_execute_node   : sqlglot AST 安全护栏校验 + 只读执行；失败则沿条件边回退至 3A（最多 N 次）
  3B. ab_diagnostic_node : 调用确定性 A/B 统计引擎（SRM 门禁下钻 + 自适应假设检验 + Bootstrap + Cohen's d）
  5. synthesize_node     : 基于确定性数据结果流式生成业务决策洞察（零数值幻觉）
"""

import json
import time
from typing import Any, Dict, List, Optional

from langgraph.graph import END, StateGraph

from app.agent.ab_engine import run_ab_experiment_diagnostic
from app.agent.chart_builder import build_echarts_option
from app.agent.sql_guard import validate_and_harden_sql
from app.agent.state import (
    ChatBIState,
    EventEmitter,
    IntentRewriteOutput,
    SQLGenerationOutput,
)
from app.core.config import get_settings
from app.core.llm import LLMUsageTracker, get_llm_client
from app.db.database import get_database
from app.rag.schema_rag import get_schema_rag


async def _noop_emitter(event_type: str, data: Dict[str, Any]) -> None:
    """默认空回调（用于非流式评测模式）"""
    return None


def _format_history_for_prompt(history: List[Dict[str, Any]]) -> str:
    if not history:
        return "（当前为首轮对话，无历史上下文）"
    lines = []
    for idx, turn in enumerate(history[-4:], start=1):
        lines.append(
            f"[第{idx}轮] 用户问: {turn.get('user_query', '')}\n"
            f"  重写问题: {turn.get('standalone_query', '')}\n"
            f"  执行SQL: {turn.get('sql', '无')}\n"
            f"  结论摘要: {str(turn.get('answer_summary', ''))[:160]}"
        )
    return "\n".join(lines)


class ChatBIAgentRunner:
    """
    封装 LangGraph 工作流的单次请求执行器。
    每次请求绑定独立的 LLMUsageTracker 与 SSE EventEmitter，确保并发安全、零状态串扰。
    """

    def __init__(
        self,
        emitter: Optional[EventEmitter] = None,
        tracker: Optional[LLMUsageTracker] = None,
    ) -> None:
        self.emitter = emitter or _noop_emitter
        self.tracker = tracker or LLMUsageTracker()
        self.llm = get_llm_client()
        self.db = get_database()
        self.rag = get_schema_rag()
        self.settings = get_settings()
        self.graph = self._compile_graph()

    # -------------------- 节点 1: 意图路由与多轮指代消解 --------------------

    async def _intent_rewrite_node(self, state: ChatBIState) -> Dict[str, Any]:
        t0 = time.perf_counter()
        await self.emitter("step", {"stage": "intent", "status": "running", "message": "正在解析业务意图与多轮上下文..."})

        history_str = _format_history_for_prompt(state.get("history", []))
        ab_list = self.db.list_ab_experiments()
        ab_list_str = json.dumps(ab_list, ensure_ascii=False)

        system_prompt = (
            "你是企业级 ChatBI 智能数据分析系统的总控路由与查询重写专家。\n"
            "你的任务是：\n"
            "1. 结合【历史对话】，将用户的最新提问改写为独立、完整、无指代歧义的中文分析问题（standalone_query）。"
            "例如用户追问“按华东区再拆一下”或“剔除退款订单重算”，必须补全前文的时间范围、指标与维度。\n"
            "2. 精准判定路由（route）：\n"
            "   - 当用户询问某个具体 A/B 实验是否显著、能不能全量上线、有没有 SRM 分流异常、或要求对某个实验做统计诊断时，选择 `ab_diagnostic`，并从下方【已知实验列表】中匹配精确的 `target_exp_id`。\n"
            "   - 当用户要求查询业务指标、聚合排行、漏斗、趋势、毛利、渠道、或仅列出有哪些实验/查看分流人数时，选择 `sql_analysis`。\n"
            "   - 纯打招呼或与数据分析完全无关的问题选择 `chitchat`。\n"
            "3. 必须严格输出 JSON，包含字段：standalone_query, route, target_exp_id, reasoning。"
        )
        user_prompt = (
            f"【已知在线 A/B 实验列表】\n{ab_list_str}\n\n"
            f"【历史对话上下文】\n{history_str}\n\n"
            f"【用户最新提问】\n{state['user_query']}"
        )

        parsed = await self.llm.chat_json(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            response_model=IntentRewriteOutput,
            tracker=self.tracker,
            temperature=0.0,
        )

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        step_info = {
            "stage": "intent",
            "status": "done",
            "elapsed_ms": elapsed_ms,
            "route": parsed.route,
            "standalone_query": parsed.standalone_query,
            "target_exp_id": parsed.target_exp_id,
            "reasoning": parsed.reasoning,
        }
        await self.emitter("step", step_info)

        trace = list(state.get("trace_steps", []))
        trace.append(step_info)
        return {
            "standalone_query": parsed.standalone_query,
            "route": parsed.route,
            "target_exp_id": parsed.target_exp_id,
            "intent_reasoning": parsed.reasoning,
            "trace_steps": trace,
        }

    def _route_after_intent(self, state: ChatBIState) -> str:
        route = state.get("route", "sql_analysis")
        if route == "ab_diagnostic" and state.get("target_exp_id"):
            return "ab_diagnostic"
        if route == "chitchat":
            return "synthesize"
        return "schema_rag"

    # -------------------- 节点 2: 混合检索 Schema & 口径 RAG --------------------

    async def _schema_rag_node(self, state: ChatBIState) -> Dict[str, Any]:
        t0 = time.perf_counter()
        enable_rag = state.get("enable_rag", True)
        enable_fewshot = state.get("enable_fewshot", True)
        query = state.get("standalone_query") or state["user_query"]
        dialect = state.get("dialect", self.db.dialect)

        await self.emitter("step", {"stage": "rag", "status": "running", "message": "正在执行混合检索（表结构 + 业务指标口径 + Few-shot）..."})

        ctx = self.rag.retrieve_context(
            query=query,
            dialect=dialect,
            top_k_tables=4,
            top_k_metrics=4,
            top_k_fewshots=3 if enable_fewshot else 0,
            use_rag=enable_rag,
        )
        if not enable_fewshot:
            ctx["formatted_fewshots"] = "（Few-shot 示范 SQL 已关闭）"

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        step_info = {
            "stage": "rag",
            "status": "done",
            "elapsed_ms": elapsed_ms,
            "encoder_mode": ctx["encoder_mode"],
            "tables": ctx["table_names"],
            "metrics": [m["metric_name"] for m in ctx["metrics"]],
        }
        await self.emitter("step", step_info)

        trace = list(state.get("trace_steps", []))
        trace.append(step_info)
        return {
            "rag_tables": ctx["table_names"],
            "rag_metrics": [m["metric_name"] for m in ctx["metrics"]],
            "rag_encoder_mode": ctx["encoder_mode"],
            "formatted_schema": ctx["formatted_schema"],
            "formatted_metrics": ctx["formatted_metrics"],
            "formatted_fewshots": ctx["formatted_fewshots"],
            "trace_steps": trace,
        }

    # -------------------- 节点 3A: Text-to-SQL 生成 & Reflexion 反思重写 --------------------

    async def _sql_generate_node(self, state: ChatBIState) -> Dict[str, Any]:
        t0 = time.perf_counter()
        retry_count = state.get("retry_count", 0)
        dialect = state.get("dialect", self.db.dialect)
        query = state.get("standalone_query") or state["user_query"]

        stage_label = f"第 {retry_count} 次 SQL 反思自修复..." if retry_count > 0 else "正在生成业务 SQL 与可视化方案..."
        await self.emitter("step", {"stage": "sql_gen", "status": "running", "attempt": retry_count + 1, "message": stage_label})

        dialect_rules = (
            "目标方言为 SQLite：日期截取月份请用 `strftime('%Y-%m', order_date)`，严禁使用 MySQL 专属的 `DATE_FORMAT`、`FIELD`、`DATE_SUB` 等函数。"
            if dialect == "sqlite"
            else "目标方言为 MySQL 8.0：日期截取月份可用 `DATE_FORMAT(order_date, '%Y-%m')`，支持标准 CTE 与窗口函数。"
        )

        system_prompt = (
            "你是资深企业级数据仓库工程师与 Text-to-SQL 专家。\n"
            f"1. {dialect_rules}\n"
            "2. 必须严格遵守【企业业务指标口径规范】中的避坑提示（例如 GMV 与净营收的状态过滤差异、JOIN 防止 budget 重复求和、除零保护 NULLIF）。\n"
            "3. 仅可使用【可用表结构】中真实存在的表名与字段名，严禁杜撰列名；只允许生成单条只读 SELECT 查询。\n"
            "4. 数值保留合理小数位（如 ROUND(..., 2)），并对输出列起清晰易读的英文别名。\n"
            "5. 必须严格输出 JSON，包含字段：thought, sql, chart_type, x_col, y_cols, chart_title。"
        )

        feedback_block = ""
        if retry_count > 0 and state.get("sql_error"):
            feedback_block = (
                f"\n\n【⚠️ 上一次生成 SQL 执行失败，请务必针对报错反思修正（第 {retry_count} 次重试）】\n"
                f"失败 SQL:\n{state.get('generated_sql', '')}\n"
                f"报错信息:\n{state.get('sql_error', '')}\n"
                "请仔细检查方言函数、字段拼写、表别名或 GROUP BY 语法并重新生成正确的 SQL。"
            )

        user_prompt = (
            f"【可用表结构 Schema】\n{state.get('formatted_schema', '')}\n\n"
            f"【企业业务指标口径规范】\n{state.get('formatted_metrics', '')}\n\n"
            f"【参考示范 SQL (Few-Shot)】\n{state.get('formatted_fewshots', '')}\n\n"
            f"【当前分析问题】\n{query}"
            f"{feedback_block}"
        )

        parsed = await self.llm.chat_json(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            response_model=SQLGenerationOutput,
            tracker=self.tracker,
            temperature=0.0,
        )

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        step_info = {
            "stage": "sql_gen",
            "status": "done",
            "attempt": retry_count + 1,
            "elapsed_ms": elapsed_ms,
            "thought": parsed.thought,
            "sql": parsed.sql,
            "chart_type": parsed.chart_type,
        }
        await self.emitter("step", step_info)

        trace = list(state.get("trace_steps", []))
        trace.append(step_info)
        return {
            "sql_thought": parsed.thought,
            "generated_sql": parsed.sql,
            "chart_hint": {
                "chart_type": parsed.chart_type,
                "x_col": parsed.x_col,
                "y_cols": parsed.y_cols,
                "chart_title": parsed.chart_title,
            },
            "trace_steps": trace,
        }

    # -------------------- 节点 4A: SQL AST 安全护栏 + 只读执行 --------------------

    async def _sql_execute_node(self, state: ChatBIState) -> Dict[str, Any]:
        t0 = time.perf_counter()
        dialect = state.get("dialect", self.db.dialect)
        raw_sql = state.get("generated_sql", "")
        retry_count = state.get("retry_count", 0)
        sql_trace = list(state.get("sql_trace", []))

        await self.emitter("step", {"stage": "sql_exec", "status": "running", "message": "正在执行 AST 安全护栏校验与数据库只读查询..."})

        # 1. sqlglot AST 安全校验与 LIMIT 注入
        guard = validate_and_harden_sql(
            raw_sql=raw_sql,
            dialect=dialect,
            default_limit=self.settings.default_sql_limit,
        )
        if not guard.is_safe:
            err = guard.error_message
            sql_trace.append({"attempt": retry_count + 1, "sql": raw_sql, "status": "guard_blocked", "error": err})
            step_info = {
                "stage": "sql_exec",
                "status": "error",
                "attempt": retry_count + 1,
                "error": err,
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            }
            await self.emitter("step", step_info)
            trace = list(state.get("trace_steps", []))
            trace.append(step_info)
            return {
                "safe_sql": "",
                "sql_result": None,
                "sql_error": err,
                "retry_count": retry_count + 1,
                "sql_trace": sql_trace,
                "trace_steps": trace,
            }

        # 2. 数据库只读执行
        try:
            res = self.db.execute_query(guard.safe_sql, max_rows=self.settings.default_sql_limit)
            sql_trace.append({
                "attempt": retry_count + 1,
                "sql": guard.safe_sql,
                "status": "success",
                "row_count": res["row_count"],
                "elapsed_ms": res["elapsed_ms"],
            })
            chart_spec = build_echarts_option(res, state.get("chart_hint"))
            step_info = {
                "stage": "sql_exec",
                "status": "done",
                "attempt": retry_count + 1,
                "safe_sql": guard.safe_sql,
                "limit_injected": guard.limit_injected,
                "row_count": res["row_count"],
                "elapsed_ms": res["elapsed_ms"],
            }
            await self.emitter("step", step_info)
            await self.emitter("sql_result", {"sql": guard.safe_sql, "result": res, "chart_spec": chart_spec})

            trace = list(state.get("trace_steps", []))
            trace.append(step_info)
            return {
                "safe_sql": guard.safe_sql,
                "sql_result": res,
                "sql_error": "",
                "chart_spec": chart_spec,
                "sql_trace": sql_trace,
                "trace_steps": trace,
            }
        except Exception as exc:
            err = f"数据库执行报错: {exc}"
            sql_trace.append({"attempt": retry_count + 1, "sql": guard.safe_sql, "status": "db_error", "error": err})
            step_info = {
                "stage": "sql_exec",
                "status": "error",
                "attempt": retry_count + 1,
                "safe_sql": guard.safe_sql,
                "error": err,
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            }
            await self.emitter("step", step_info)
            trace = list(state.get("trace_steps", []))
            trace.append(step_info)
            return {
                "safe_sql": guard.safe_sql,
                "sql_result": None,
                "sql_error": err,
                "retry_count": retry_count + 1,
                "sql_trace": sql_trace,
                "trace_steps": trace,
            }

    def _route_after_sql_exec(self, state: ChatBIState) -> str:
        """有环条件边：执行报错且允许反思重试时，回退至 sql_generate_node"""
        if state.get("sql_error"):
            enable_reflexion = state.get("enable_reflexion", True)
            max_retries = state.get("max_sql_retries", self.settings.max_sql_retries)
            if enable_reflexion and state.get("retry_count", 0) <= max_retries:
                return "sql_generate"
        return "synthesize"

    # -------------------- 节点 3B: 确定性 A/B 实验诊断工具 --------------------

    async def _ab_diagnostic_node(self, state: ChatBIState) -> Dict[str, Any]:
        t0 = time.perf_counter()
        exp_id = state.get("target_exp_id") or ""
        await self.emitter(
            "step",
            {"stage": "ab_tool", "status": "running", "message": f"正在调用确定性统计引擎诊断实验 {exp_id}（SRM 门禁 + 自适应检验 + Bootstrap）..."},
        )

        ab_res = run_ab_experiment_diagnostic(exp_id)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        step_info = {
            "stage": "ab_tool",
            "status": "done",
            "exp_id": exp_id,
            "aborted_by_srm": ab_res.get("aborted_by_srm", False),
            "decision": ab_res.get("decision", ""),
            "elapsed_ms": elapsed_ms,
        }
        await self.emitter("step", step_info)
        await self.emitter("ab_result", {"ab_result": ab_res, "chart_spec": ab_res.get("chart_spec")})

        trace = list(state.get("trace_steps", []))
        trace.append(step_info)
        return {
            "ab_result": ab_res,
            "chart_spec": ab_res.get("chart_spec"),
            "trace_steps": trace,
        }

    # -------------------- 节点 5: 确定性事实驱动的业务解读与流式输出 --------------------

    async def _synthesize_node(self, state: ChatBIState) -> Dict[str, Any]:
        t0 = time.perf_counter()
        route = state.get("route", "sql_analysis")
        stream_mode = state.get("stream_final_answer", True)
        query = state.get("standalone_query") or state["user_query"]

        await self.emitter("step", {"stage": "synthesize", "status": "running", "message": "正在生成数据洞察与决策建议..."})

        if route == "chitchat":
            messages = [
                {
                    "role": "system",
                    "content": (
                        "你是企业级 ChatBI 智能数据分析与 A/B 实验诊断助手。"
                        "请礼貌简洁地回应用户，并引导用户提出业务数据分析问题（如 GMV/净营收、品类毛利、渠道质量、转化漏斗）"
                        "或 A/B 实验统计诊断问题（如 EXP_2026_01 ~ EXP_2026_04）。"
                    ),
                },
                {"role": "user", "content": state["user_query"]},
            ]
        elif route == "ab_diagnostic" and state.get("ab_result"):
            ab_json = json.dumps(state["ab_result"], ensure_ascii=False, indent=2)
            messages = [
                {
                    "role": "system",
                    "content": (
                        "你是资深互联网数据科学专家。请根据底层确定性统计引擎返回的 JSON 事实，输出一份结构清晰、严谨务实的中文《A/B 实验统计诊断与业务决策报告》。\n"
                        "严格遵守：\n"
                        "1. 所有数字（样本量、卡方值、p值、均值、提升率、Cohen's d、Bootstrap 置信区间）必须 100% 忠实于输入 JSON，严禁臆造或重算。\n"
                        "2. 如果 aborted_by_srm 为 true，必须把【SRM 严重异常熔断拦截】与【分设备端根因定位】放在最醒目位置，给出具体工程排查建议。\n"
                        "3. 使用清晰的 Markdown 分节：核心决策结论、SRM 流量健康度、统计检验方法与结果、业务落地建议。"
                    ),
                },
                {"role": "user", "content": f"用户问题：{query}\n\n确定性统计诊断结果 JSON：\n{ab_json}"},
            ]
        elif state.get("sql_error") or not state.get("sql_result"):
            messages = [
                {
                    "role": "system",
                    "content": "你是严谨的数据分析助手。当前 SQL 经过重试仍未能成功执行，请如实向用户说明失败原因，并建议用户如何澄清指标或表范围，严禁编造数据。",
                },
                {
                    "role": "user",
                    "content": f"用户问题：{query}\n最后尝试 SQL：{state.get('generated_sql', '')}\n错误信息：{state.get('sql_error', '查询结果异常')}",
                },
            ]
        else:
            res = state["sql_result"]
            preview_rows = res["rows"][:30]
            data_payload = json.dumps(
                {
                    "columns": res["columns"],
                    "row_count": res["row_count"],
                    "truncated": res["truncated"],
                    "rows_preview": preview_rows,
                },
                ensure_ascii=False,
            )
            messages = [
                {
                    "role": "system",
                    "content": (
                        "你是资深商业数据分析师。请严格基于下方数据库查询返回的真实结果，回答用户的业务问题。\n"
                        "要求：\n"
                        "1. 绝对忠实于返回数据，严禁捏造任何不存在的数字。\n"
                        "2. 先用 1-2 句话给出【核心结论】，再提炼 2-3 条关键数据发现或异常亮点，最后给出简短的【业务行动建议】。\n"
                        "3. 简明扼要、重点加粗，避免冗长废话。"
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"用户问题：{query}\n"
                        f"执行 SQL：{state.get('safe_sql', '')}\n"
                        f"查询结果 JSON：\n{data_payload}"
                    ),
                },
            ]

        if stream_mode:
            chunks: List[str] = []
            async for token in self.llm.stream_text(messages, tracker=self.tracker, temperature=0.2):
                chunks.append(token)
                await self.emitter("token", {"content": token})
            final_text = "".join(chunks).strip()
        else:
            final_text = await self.llm.chat_text(messages, tracker=self.tracker, temperature=0.1)

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        step_info = {"stage": "synthesize", "status": "done", "elapsed_ms": elapsed_ms}
        await self.emitter("step", step_info)

        trace = list(state.get("trace_steps", []))
        trace.append(step_info)
        return {
            "final_answer": final_text,
            "trace_steps": trace,
        }

    # -------------------- 编译 LangGraph 有环状态机 --------------------

    def _compile_graph(self):
        wf = StateGraph(ChatBIState)

        wf.add_node("intent_rewrite", self._intent_rewrite_node)
        wf.add_node("schema_rag", self._schema_rag_node)
        wf.add_node("sql_generate", self._sql_generate_node)
        wf.add_node("sql_execute", self._sql_execute_node)
        wf.add_node("ab_diagnostic", self._ab_diagnostic_node)
        wf.add_node("synthesize", self._synthesize_node)

        wf.set_entry_point("intent_rewrite")

        wf.add_conditional_edges(
            "intent_rewrite",
            self._route_after_intent,
            {
                "schema_rag": "schema_rag",
                "ab_diagnostic": "ab_diagnostic",
                "synthesize": "synthesize",
            },
        )

        wf.add_edge("schema_rag", "sql_generate")
        wf.add_edge("sql_generate", "sql_execute")

        # 核心有环反馈边：SQL 安全拦截或执行报错时触发 Reflexion 自修复
        wf.add_conditional_edges(
            "sql_execute",
            self._route_after_sql_exec,
            {
                "sql_generate": "sql_generate",
                "synthesize": "synthesize",
            },
        )

        wf.add_edge("ab_diagnostic", "synthesize")
        wf.add_edge("synthesize", END)

        return wf.compile()

    async def run(
        self,
        user_query: str,
        session_id: str = "default",
        history: Optional[List[Dict[str, Any]]] = None,
        enable_rag: bool = True,
        enable_fewshot: bool = True,
        enable_reflexion: bool = True,
        max_sql_retries: Optional[int] = None,
        stream_final_answer: bool = True,
    ) -> Dict[str, Any]:
        """执行单次完整工作流并返回最终状态与 Token 指标"""
        init_state: ChatBIState = {
            "session_id": session_id,
            "user_query": user_query,
            "history": history or [],
            "dialect": self.db.dialect,
            "enable_rag": enable_rag,
            "enable_fewshot": enable_fewshot,
            "enable_reflexion": enable_reflexion,
            "max_sql_retries": self.settings.max_sql_retries if max_sql_retries is None else max_sql_retries,
            "stream_final_answer": stream_final_answer,
            "retry_count": 0,
            "sql_trace": [],
            "trace_steps": [],
            "cache_hit": False,
        }
        final_state = await self.graph.ainvoke(init_state)
        final_state["usage"] = self.tracker.to_dict()
        return final_state
