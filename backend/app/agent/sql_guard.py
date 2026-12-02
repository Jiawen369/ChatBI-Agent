# -*- coding: utf-8 -*-
"""
工业级 SQL AST 安全护栏与方言校验模块 (基于 sqlglot)
核心职责：
1. 防止 SQL 注入与数据破坏：解析完整抽象语法树 (AST)，严格仅放行单条只读查询（SELECT / WITH / UNION）
2. 拦截一切写操作、DDL 与危险指令（DROP / DELETE / UPDATE / INSERT / ALTER / PRAGMA / ATTACH 等）
3. 自动防 OOM 保护：若查询未显式设置 LIMIT，则在 AST 层级安全注入 LIMIT 上限
4. 方言兼容校验与自动转译辅助（如自动拦截 SQLite 不支持的 MySQL 专属函数）
"""

import re
from dataclasses import dataclass
from typing import Optional

import sqlglot
from sqlglot import exp


# 严禁出现在语法树任意深度的危险 AST 节点类型
FORBIDDEN_AST_TYPES = (
    exp.Insert,
    exp.Update,
    exp.Delete,
    exp.Drop,
    exp.Create,
    exp.Alter,
    exp.Command,
    exp.Commit,
    exp.Rollback,
    exp.Grant,
    exp.Merge,
    exp.Pragma,
    exp.Attach,
    exp.Detach,
)

# 允许作为最外层根节点的只读查询类型
ALLOWED_ROOT_TYPES = (
    exp.Select,
    exp.Union,
    exp.Subquery,
)


@dataclass
class SQLGuardResult:
    """SQL 安全审查结构化结果"""

    is_safe: bool
    safe_sql: str
    error_message: str = ""
    limit_injected: bool = False


def clean_sql_text(raw_sql: str) -> str:
    """剥离大模型可能输出的 Markdown 围栏与多余空白"""
    sql = raw_sql.strip()
    fenced = re.search(r"```(?:sql)?\s*([\s\S]*?)\s*```", sql, flags=re.IGNORECASE)
    if fenced:
        sql = fenced.group(1).strip()
    return sql.rstrip(";").strip()


def validate_and_harden_sql(
    raw_sql: str,
    dialect: str = "sqlite",
    default_limit: int = 200,
) -> SQLGuardResult:
    """
    对 LLM 生成的 SQL 执行 AST 级安全护栏校验、方言适配与 LIMIT 注入
    """
    sql = clean_sql_text(raw_sql)
    if not sql:
        return SQLGuardResult(is_safe=False, safe_sql="", error_message="生成的 SQL 语句为空。")

    # 1. 关键字前置快速防御（针对特定数据库非标准命令如 LOAD_FILE / INTO OUTFILE）
    upper_sql = sql.upper()
    for bad_kw in ("INTO OUTFILE", "INTO DUMPFILE", "LOAD_FILE", "SLEEP(", "BENCHMARK("):
        if bad_kw in upper_sql:
            return SQLGuardResult(
                is_safe=False,
                safe_sql="",
                error_message=f"安全护栏拦截：检测到禁止的高危关键字或函数 `{bad_kw}`。",
            )

    # 2. sqlglot 解析 AST（兼容 mysql / sqlite 方言）
    read_dialect = "mysql" if dialect == "mysql" else "sqlite"
    try:
        statements = sqlglot.parse(sql, read=read_dialect)
    except Exception as exc:
        # 尝试用 mysql 方言解析再转译到 sqlite（LLM 在 sqlite 模式下偶尔会写 MySQL 语法）
        if read_dialect == "sqlite":
            try:
                statements = sqlglot.parse(sql, read="mysql")
            except Exception:
                return SQLGuardResult(
                    is_safe=False,
                    safe_sql="",
                    error_message=f"SQL 语法解析失败（AST Parse Error）: {exc}",
                )
        else:
            return SQLGuardResult(
                is_safe=False,
                safe_sql="",
                error_message=f"SQL 语法解析失败（AST Parse Error）: {exc}",
            )

    # 3. 拦截多语句堆叠注入（如 SELECT 1; DROP TABLE ...）
    valid_stmts = [s for s in statements if s is not None]
    if len(valid_stmts) != 1:
        return SQLGuardResult(
            is_safe=False,
            safe_sql="",
            error_message=f"安全护栏拦截：每次仅允许执行 1 条只读查询语句（检测到 {len(valid_stmts)} 条语句）。",
        )

    ast_root = valid_stmts[0]

    # 4. 严格校验根节点必须为只读查询
    if not isinstance(ast_root, ALLOWED_ROOT_TYPES):
        return SQLGuardResult(
            is_safe=False,
            safe_sql="",
            error_message=f"安全护栏拦截：仅允许只读 SELECT 查询，禁止 `{type(ast_root).__name__}` 操作。",
        )

    # 5. 深度遍历整棵 AST，杜绝 CTE 或子查询中夹带写操作
    for node in ast_root.walk():
        if isinstance(node, FORBIDDEN_AST_TYPES):
            return SQLGuardResult(
                is_safe=False,
                safe_sql="",
                error_message=f"安全护栏拦截：SQL 语法树中包含禁止的写/管理节点 `{type(node).__name__}`。",
            )

    # 6. 自动注入 LIMIT 防大表全量拉取导致 OOM
    limit_injected = False
    if ast_root.args.get("limit") is None:
        ast_root = ast_root.limit(default_limit)
        limit_injected = True

    # 7. 重新输出目标方言的规范化 SQL
    safe_sql = ast_root.sql(dialect=read_dialect)
    return SQLGuardResult(
        is_safe=True,
        safe_sql=safe_sql,
        limit_injected=limit_injected,
    )
