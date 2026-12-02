# ChatBI-Agent：企业级智能数据分析与 A/B 实验诊断智能体

面向真实企业数仓场景的生产级 **Text-to-SQL + 混合检索 Schema RAG + 确定性 A/B 实验诊断** 智能体系统。采用 **LangGraph 有环状态机**、**FastAPI 异步 SSE 流式网关**、**Redis 会话记忆/查询缓存/限流** 与 **sqlglot AST 安全护栏**，支持 **MySQL 8.0 / SQLite 双模式数仓**，内置完整 **黄金评测集与消融实验框架**。

---

## 核心工程架构

```mermaid
flowchart TD
    User["用户自然语言提问 / 多轮追问"] --> API["FastAPI 异步网关 (SSE 流式推送 + Redis 限流)"]
    API --> Cache{"Redis 查询缓存命中?"}
    Cache -- "命中 (ms级返回)" --> UI["Web 分析台 (思维链 + ECharts图表 + 流式解读)"]
    Cache -- "未命中" --> Rewrite["节点1: 意图路由 & 多轮指代消解 (Redis Session)"]
    Rewrite --> RAG["节点2: 混合检索 Schema RAG (BM25 + 向量 + RRF + 外键补全)"]
    RAG --> Router{"任务路由"}
    Router -- "sql_analysis" --> SQLGen["节点3A: Text-to-SQL 生成 (Pydantic 结构化输出)"]
    SQLGen --> Guard["节点4A: sqlglot AST 安全护栏 (只读校验 + LIMIT) & 执行"]
    Guard -- "拦截/报错 (<=3次)" --> SQLGen
    Guard -- "执行成功" --> Synth["节点5: ECharts 图表规格生成 & 流式业务洞察"]
    Router -- "ab_diagnostic" --> ABTool["节点3B: 确定性 A/B 统计引擎 (SRM 门禁下钻 + 自适应检验 + Bootstrap)"]
    ABTool --> Synth
    Synth --> Save["回写 Redis 多轮记忆 & 查询缓存"]
    Save --> UI
```

## 六大核心技术亮点

1. **多表企业数仓与口径防幻觉（混合 RAG + 外键拓扑补全）**：
   - 构建 9 张高仿真电商与实验平台表（约 24.6 万行，含 GMV vs 净营收、活动 ROI 防 `budget` 重复聚合、渠道 `LEFT JOIN` 等经典数仓陷阱）及 18 条业务口径规范字典。
   - 采用 `jieba + BM25Okapi`（稀疏路）+ 稠密语义检索（支持外部 Embedding API / 本地模型 / 字符 N-gram SVD 自适应）+ **RRF 倒数排名融合** + **外键拓扑图自动补全**。
2. **SQL AST 安全护栏与 Reflexion 自修复闭环**：
   - 基于 `sqlglot` 解析完整 SQL 抽象语法树，强制仅放行单条只读 `SELECT/WITH/UNION` 语句，深度遍历 AST 拦截任何写/DDL/堆叠注入指令，并自动注入 `LIMIT` 防止 OOM。
   - 护栏拦截或数据库执行报错时，捕获报错上下文自动回退触发有界 Reflexion 反思重写（最多 3 次）。
3. **LLM 认知规划与确定性统计计算解耦（零计算幻觉）**：
   - 针对在线 A/B 实验诊断，通过 LLM 完成实验实体消歧并路由至确定性 SciPy 统计引擎：前置 **SRM 卡方门禁**（异常时自动按 `device_os` 下钻定位崩溃端）$\rightarrow$ 正态性与 Levene 方差齐性检验 $\rightarrow$ 自适应路由（比例 Z 检验 / Student's t / Welch's t / Mann-Whitney U）$\rightarrow$ 向量化 **Bootstrap ($B=2000$)** 与 **Cohen's $d$** 效应量评估。
4. **FastAPI 全异步 SSE 流式推送 + ECharts 交互分析台**：
   - 通过 `EventSourceResponse` 实时推送 Agent 节点思维链、SQL 纠错轨迹、交互式 ECharts 图表与 Token 流式解读。
5. **Redis 会话记忆、查询缓存与限流**：
   - 使用异步 Redis 实现多轮追问上下文持久化、高频查询结果缓存（附实时缓存命中率监控）与分钟级 API 限流，并内置优雅降级机制。
6. **客观可复现的自动化评测与消融压测体系**：
   - 内置 24 道分层黄金测试集（`L1 单表口径` / `L2 多表 JOIN 陷阱` / `L3 多轮追问` / `L4 A/B 统计诊断`），通过对比真实数据库执行结果集自动计算 **Execution Accuracy (EX)**，一键输出 `v0_baseline` / `v1_rag_only` / `v2_full_agent` 消融实验报告与并发压测指标。

---

## 快速启动指南

### 1. 安装依赖与配置环境变量
```bash
pip install -r requirements.txt
copy .env.example .env
```
打开 `.env`，填入您的 `LLM_API_KEY`（如 DeepSeek API Key）；若希望直连本地 MySQL 8.0，可设置 `DB_TYPE=mysql` 并填入 `MYSQL_PASSWORD`（默认 `DB_TYPE=sqlite` 零配置即可启动）。

### 2. 初始化企业级多表数仓（约 24.6 万行）
```bash
# 初始化 SQLite 演示库
python scripts/init_enterprise_db.py --db sqlite

# 若需同步初始化本地 MySQL 8.0 生产库（需先在 .env 或参数中提供密码）
python scripts/init_enterprise_db.py --db mysql --mysql-password 你的密码
```

### 3. 运行核心引擎单元自检（零 Token 消耗）
```bash
python tests/test_core_modules.py
```

### 4. 启动 FastAPI 异步后端与 Web 分析台
```bash
cd backend
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```
浏览器访问 `http://127.0.0.1:8000` 即可体验完整 ChatBI 流式分析台，访问 `http://127.0.0.1:8000/docs` 查看 Swagger API 文档。

### 5. 运行自动化黄金评测（消融实验）与并发压测
```bash
# 运行 3 组消融实验并自动生成 docs/eval_report.md
python scripts/run_benchmark.py --modes v0_baseline v1_rag_only v2_full_agent

# 运行 FastAPI + Redis 缓存并发压测（需先启动后端服务）
python scripts/run_load_test.py --concurrency 10 --requests 50
```
