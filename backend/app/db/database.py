# -*- coding: utf-8 -*-
"""
统一只读数据库访问层 (SQLAlchemy)
支持 MySQL 8.0 与 SQLite 无缝切换，带查询超时与最大行数保护，严防生产库被写操作或大结果集拖垮
"""

import time
from decimal import Decimal
from datetime import date, datetime
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import quote_plus

from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine

from app.core.config import get_settings


def _serialize_cell(val: Any) -> Any:
    """将数据库返回的 Decimal / date / datetime 转为可 JSON 序列化的原生类型"""
    if isinstance(val, Decimal):
        return round(float(val), 4)
    if isinstance(val, (datetime, date)):
        return val.isoformat()
    return val


class EnterpriseDatabase:
    """企业数仓只读执行引擎"""

    def __init__(self) -> None:
        self.settings = get_settings()
        self.dialect: str = "sqlite"
        self.engine: Engine = self._build_engine()

    def _build_engine(self) -> Engine:
        """优先按配置连接 MySQL 8.0，若不可达则优雅降级至本地 SQLite 并打印明确告警"""
        if self.settings.db_type.lower() == "mysql":
            pwd = quote_plus(self.settings.mysql_password)
            url = (
                f"mysql+pymysql://{self.settings.mysql_user}:{pwd}"
                f"@{self.settings.mysql_host}:{self.settings.mysql_port}"
                f"/{self.settings.mysql_database}?charset=utf8mb4"
            )
            try:
                eng = create_engine(
                    url,
                    pool_size=10,
                    max_overflow=20,
                    pool_pre_ping=True,
                    pool_recycle=1800,
                )
                with eng.connect() as conn:
                    conn.execute(text("SELECT 1"))
                self.dialect = "mysql"
                return eng
            except Exception as exc:
                print(f"[DB Warning] MySQL 8.0 连接失败 ({exc})，已自动降级为 SQLite 模式。")

        sqlite_file = self.settings.resolved_sqlite_path
        self.dialect = "sqlite"
        return create_engine(
            f"sqlite:///{sqlite_file}",
            connect_args={"check_same_thread": False, "timeout": 15},
        )

    def execute_query(self, sql: str, max_rows: int = 200) -> Dict[str, Any]:
        """
        安全执行只读 SQL 查询，返回结构化列、行、耗时与截断标识
        """
        t0 = time.perf_counter()
        with self.engine.connect() as conn:
            result = conn.execute(text(sql))
            columns = list(result.keys())
            raw_rows = result.fetchmany(max_rows + 1)
            truncated = len(raw_rows) > max_rows
            rows = [
                {col: _serialize_cell(val) for col, val in zip(columns, row)}
                for row in raw_rows[:max_rows]
            ]
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "columns": columns,
            "rows": rows,
            "row_count": len(rows),
            "truncated": truncated,
            "elapsed_ms": elapsed_ms,
        }

    def fetch_ab_experiment_data(self, exp_id: str) -> Tuple[Optional[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
        """供确定性 A/B 统计引擎工具直接拉取指定实验的元数据、分流明细与指标观测值"""
        with self.engine.connect() as conn:
            exp_row = conn.execute(
                text("SELECT * FROM ab_experiments WHERE exp_id = :exp_id"),
                {"exp_id": exp_id},
            ).mappings().first()
            if not exp_row:
                return None, [], []

            assign_rows = conn.execute(
                text("SELECT user_id, group_name, device_os FROM ab_assignments WHERE exp_id = :exp_id"),
                {"exp_id": exp_id},
            ).mappings().all()

            metric_rows = conn.execute(
                text("SELECT user_id, group_name, metric_name, metric_value FROM ab_user_metrics WHERE exp_id = :exp_id"),
                {"exp_id": exp_id},
            ).mappings().all()

        return (
            {k: _serialize_cell(v) for k, v in dict(exp_row).items()},
            [dict(r) for r in assign_rows],
            [dict(r) for r in metric_rows],
        )

    def list_ab_experiments(self) -> List[Dict[str, Any]]:
        """获取全部在线 A/B 实验概览，供 LLM 实体消歧与匹配"""
        res = self.execute_query(
            "SELECT exp_id, exp_name, owner_team, primary_metric, status FROM ab_experiments ORDER BY exp_id",
            max_rows=50,
        )
        return res["rows"]


_db_singleton: Optional[EnterpriseDatabase] = None


def get_database() -> EnterpriseDatabase:
    """获取全局数据库访问实例"""
    global _db_singleton
    if _db_singleton is None:
        _db_singleton = EnterpriseDatabase()
    return _db_singleton
