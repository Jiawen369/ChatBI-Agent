# -*- coding: utf-8 -*-
"""
系统统一配置管理模块 (Pydantic Settings)
从项目根目录 .env 文件及系统环境变量加载全部配置
"""

from functools import lru_cache
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent


class Settings(BaseSettings):
    """全局强类型配置类"""

    # LLM 大模型配置（默认适配 DeepSeek-V3）
    llm_api_key: str = ""
    llm_base_url: str = "https://api.deepseek.com/v1"
    llm_model: str = "deepseek-chat"
    llm_temperature: float = 0.0
    llm_timeout: int = 60
    llm_trust_env: bool = False  # 默认直连国内 API，避免本地 SOCKS 代理冲突

    # Embedding 向量检索配置（api / local / auto）
    embedding_provider: str = "auto"
    embedding_api_key: str = ""
    embedding_base_url: str = "https://api.siliconflow.cn/v1"
    embedding_model: str = "BAAI/bge-m3"
    local_embedding_model: str = "BAAI/bge-small-zh-v1.5"

    # 数据库配置（支持 mysql / sqlite 双模式）
    db_type: str = "sqlite"
    mysql_host: str = "127.0.0.1"
    mysql_port: int = 3306
    mysql_user: str = "root"
    mysql_password: str = ""
    mysql_database: str = "chatbi_enterprise"
    sqlite_path: str = "data/chatbi_enterprise.db"

    # Redis 配置（多轮记忆 / 语义查询缓存 / 限流）
    redis_enabled: bool = True
    redis_host: str = "127.0.0.1"
    redis_port: int = 6379
    redis_db: int = 0
    redis_password: str = ""
    redis_session_ttl: int = 86400
    redis_cache_ttl: int = 3600

    # Agent 安全与运行策略参数
    max_sql_retries: int = 3
    default_sql_limit: int = 200
    enable_semantic_cache: bool = True
    rate_limit_per_minute: int = 30

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @property
    def resolved_sqlite_path(self) -> Path:
        p = Path(self.sqlite_path)
        return p if p.is_absolute() else (PROJECT_ROOT / p)

    @property
    def knowledge_dir(self) -> Path:
        return PROJECT_ROOT / "data" / "knowledge"


@lru_cache()
def get_settings() -> Settings:
    """获取全局单例配置"""
    return Settings()
