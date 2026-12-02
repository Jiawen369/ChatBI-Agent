# -*- coding: utf-8 -*-
"""
企业级混合检索 Schema Linking & 业务口径知识库 RAG 引擎
核心技术亮点：
1. 双路混合检索：
   - 稀疏路：jieba 中文分词 + BM25Okapi（精确命中表名、字段名、英文指标如 GMV/LTV/SRM/EXP_2026_01）
   - 稠密路：支持三模自适应（OpenAI兼容 Embedding API -> 本地 BGE 模型 -> 字符 N-gram TF-IDF + SVD 稠密语义空间）
2. RRF（Reciprocal Rank Fusion）倒数排名融合，消除稀疏与稠密分数尺度不一致问题
3. 外键拓扑邻接补全（FK Graph Expansion）：自动补齐多表 JOIN 所需的桥接表与指标口径依赖表
"""

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import jieba
import numpy as np
from openai import OpenAI
from rank_bm25 import BM25Okapi
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from app.core.config import get_settings

# 降低 jieba 初始化日志噪声
jieba.setLogLevel(jieba.logging.WARNING)


def _tokenize_zh_en(text: str) -> List[str]:
    """中英混合分词：保留英文标识符（含下划线如 EXP_2026_01、pay_amount）与中文词元"""
    text = text.lower()
    # 先抽取英文/数字/下划线词元，再对中文做 jieba 精确分词
    en_tokens = re.findall(r"[a-z0-9_]+", text)
    zh_only = re.sub(r"[a-z0-9_]+", " ", text)
    zh_tokens = [t.strip() for t in jieba.lcut(zh_only) if len(t.strip()) >= 1 and not re.match(r"^[\W_]+$", t)]
    return en_tokens + zh_tokens


class HybridDenseEncoder:
    """
    自适应稠密向量编码器：
    - api 模式：调用外部 Embedding API（如硅基流动 BAAI/bge-m3 或阿里云 text-embedding-v3）
    - local 模式：加载本地 sentence-transformers 模型
    - svd 模式（零外部依赖兜底）：Char-WB (2~4gram) + Word TF-IDF 投影至 L2 归一化低维稠密语义空间
    """

    def __init__(self) -> None:
        self.settings = get_settings()
        self.mode: str = "svd"
        self._api_client: Optional[OpenAI] = None
        self._local_model: Any = None
        self._vectorizer: Optional[TfidfVectorizer] = None
        self._svd: Optional[TruncatedSVD] = None
        self._init_backend()

    def _init_backend(self) -> None:
        provider = self.settings.embedding_provider.lower()
        if provider in ("api", "auto") and self.settings.embedding_api_key:
            self._api_client = OpenAI(
                api_key=self.settings.embedding_api_key,
                base_url=self.settings.embedding_base_url,
                timeout=30,
            )
            self.mode = "api"
            return

        if provider in ("local",):
            try:
                from sentence_transformers import SentenceTransformer

                self._local_model = SentenceTransformer(self.settings.local_embedding_model)
                self.mode = "local"
                return
            except Exception as exc:
                print(f"[RAG Warning] 本地 Embedding 模型加载失败 ({exc})，降级为轻量 SVD 稠密语义空间。")

        self.mode = "svd"

    def fit_encode(self, texts: List[str]) -> np.ndarray:
        """构建语料库稠密向量矩阵（L2 归一化）"""
        if self.mode == "api" and self._api_client is not None:
            try:
                resp = self._api_client.embeddings.create(
                    model=self.settings.embedding_model,
                    input=texts,
                )
                vecs = np.array([d.embedding for d in resp.data], dtype=np.float32)
                return normalize(vecs, norm="l2")
            except Exception as exc:
                print(f"[RAG Warning] Embedding API 调用失败 ({exc})，降级为轻量 SVD 稠密语义空间。")
                self.mode = "svd"

        if self.mode == "local" and self._local_model is not None:
            vecs = self._local_model.encode(texts, normalize_embeddings=True)
            return np.asarray(vecs, dtype=np.float32)

        # 字符级 n-gram 捕捉中文语义局部重合（如“退款率”与“退货比例”、“销售额”与“净营收”）
        self._vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=1)
        tfidf_mat = self._vectorizer.fit_transform(texts)
        n_comp = min(64, max(2, min(tfidf_mat.shape) - 1))
        self._svd = TruncatedSVD(n_components=n_comp, random_state=42)
        dense = self._svd.fit_transform(tfidf_mat)
        return normalize(dense.astype(np.float32), norm="l2")

    def encode_query(self, query: str) -> np.ndarray:
        """将单条用户问句编码为 L2 归一化稠密向量"""
        if self.mode == "api" and self._api_client is not None:
            resp = self._api_client.embeddings.create(
                model=self.settings.embedding_model,
                input=[query],
            )
            vec = np.array([resp.data[0].embedding], dtype=np.float32)
            return normalize(vec, norm="l2")[0]

        if self.mode == "local" and self._local_model is not None:
            vec = self._local_model.encode([query], normalize_embeddings=True)
            return np.asarray(vec[0], dtype=np.float32)

        assert self._vectorizer is not None and self._svd is not None
        q_tfidf = self._vectorizer.transform([query])
        q_dense = self._svd.transform(q_tfidf)
        return normalize(q_dense.astype(np.float32), norm="l2")[0]


class _HybridCollection:
    """单个知识集合（表结构 / 指标口径 / Few-shot SQL）的双路混合检索与 RRF 融合器"""

    def __init__(self, items: List[Dict[str, Any]], doc_texts: List[str], encoder: HybridDenseEncoder) -> None:
        self.items = items
        self.doc_texts = doc_texts
        self.encoder = encoder
        self.tokenized_corpus = [_tokenize_zh_en(t) for t in doc_texts]
        self.bm25 = BM25Okapi(self.tokenized_corpus)
        self.dense_matrix = encoder.fit_encode(doc_texts)

    def search(self, query: str, top_k: int = 4, rrf_k: int = 60) -> List[Tuple[Dict[str, Any], float]]:
        """执行 BM25 + 稠密余弦相似度双路召回，并以 RRF 融合排序"""
        if not self.items:
            return []

        # 1. BM25 稀疏检索排序
        q_tokens = _tokenize_zh_en(query)
        bm25_scores = self.bm25.get_scores(q_tokens)
        bm25_order = np.argsort(-bm25_scores)
        bm25_rank = {int(idx): rank + 1 for rank, idx in enumerate(bm25_order)}

        # 2. 稠密语义检索排序
        q_vec = self.encoder.encode_query(query)
        dense_scores = self.dense_matrix @ q_vec
        dense_order = np.argsort(-dense_scores)
        dense_rank = {int(idx): rank + 1 for rank, idx in enumerate(dense_order)}

        # 3. RRF 倒数排名融合
        fused: List[Tuple[int, float]] = []
        for idx in range(len(self.items)):
            # 若 BM25 得分为 0，降低其稀疏路权重，避免无关文档因排名靠前混入
            w_bm25 = 1.0 if bm25_scores[idx] > 0 else 0.2
            score = w_bm25 / (rrf_k + bm25_rank[idx]) + 1.0 / (rrf_k + dense_rank[idx])
            fused.append((idx, float(score)))

        fused.sort(key=lambda x: x[1], reverse=True)
        return [(self.items[idx], round(score, 5)) for idx, score in fused[:top_k]]


class EnterpriseSchemaRAG:
    """
    企业级 ChatBI 知识库统一检索引擎
    同时管理三类异构知识：
    1. 表结构元数据（schema_metadata.json）+ 外键拓扑图自动补全
    2. 业务指标口径字典（metric_glossary.json）
    3. Few-shot 示范 SQL 样本库（few_shot_sql.json）
    """

    def __init__(self, knowledge_dir: Optional[Path] = None) -> None:
        settings = get_settings()
        self.knowledge_dir = knowledge_dir or settings.knowledge_dir

        with open(self.knowledge_dir / "schema_metadata.json", "r", encoding="utf-8") as f:
            self.schemas: List[Dict[str, Any]] = json.load(f)
        with open(self.knowledge_dir / "metric_glossary.json", "r", encoding="utf-8") as f:
            self.metrics: List[Dict[str, Any]] = json.load(f)
        with open(self.knowledge_dir / "few_shot_sql.json", "r", encoding="utf-8") as f:
            self.few_shots: List[Dict[str, Any]] = json.load(f)

        self.schema_map: Dict[str, Dict[str, Any]] = {s["table_name"]: s for s in self.schemas}

        # 独立构建三路编码器与检索索引
        self.schema_encoder = HybridDenseEncoder()
        self.metric_encoder = HybridDenseEncoder()
        self.fewshot_encoder = HybridDenseEncoder()

        schema_texts = [
            f"{s['table_name']} {s['business_name']} {s['description']} "
            + " ".join([f"{c['name']} {c['desc']}" for c in s["columns"]])
            for s in self.schemas
        ]
        metric_texts = [
            f"{m['metric_name']} {' '.join(m['aliases'])} {m['definition']} {m['formula']} {m['pitfall_warning']}"
            for m in self.metrics
        ]
        fewshot_texts = [
            f"{fs['question']} {' '.join(fs['tables'])} {fs['explanation']}"
            for fs in self.few_shots
        ]

        self.schema_index = _HybridCollection(self.schemas, schema_texts, self.schema_encoder)
        self.metric_index = _HybridCollection(self.metrics, metric_texts, self.metric_encoder)
        self.fewshot_index = _HybridCollection(self.few_shots, fewshot_texts, self.fewshot_encoder)

    def retrieve_context(
        self,
        query: str,
        dialect: str = "sqlite",
        top_k_tables: int = 4,
        top_k_metrics: int = 4,
        top_k_fewshots: int = 3,
        use_rag: bool = True,
    ) -> Dict[str, Any]:
        """
        检索与当前问题最相关的表结构、业务口径与 Few-shot SQL。
        当 use_rag=False 时（用于消融实验 v0 Baseline），退化为全量表结构直接拼接、不注入业务口径与 Few-shot。
        """
        if not use_rag:
            all_table_names = [s["table_name"] for s in self.schemas]
            return {
                "tables": self.schemas,
                "table_names": all_table_names,
                "metrics": [],
                "few_shots": [],
                "formatted_schema": self._format_schemas(self.schemas),
                "formatted_metrics": "（无业务指标口径注入）",
                "formatted_fewshots": "（无示范 SQL 注入）",
                "encoder_mode": "disabled_baseline",
            }

        # 1. 混合检索三路召回
        table_hits = self.schema_index.search(query, top_k=top_k_tables)
        metric_hits = self.metric_index.search(query, top_k=top_k_metrics)
        fewshot_hits = self.fewshot_index.search(query, top_k=top_k_fewshots)

        # 仅保留高置信度 Top-3 表，防止无关表污染 Prompt 上下文
        selected_table_names: Set[str] = {item["table_name"] for item, _ in table_hits[:3]}

        # 2. 外键拓扑与口径依赖自动补全（FK Graph Expansion）
        # 仅将 Top-2 核心业务口径强依赖的表并入上下文，兼顾高召回与高精度
        for m, _ in metric_hits[:2]:
            for tname in m.get("tables", []):
                if tname in self.schema_map:
                    selected_table_names.add(tname)

        # 外键桥接补全：订单明细表同时连接 fact_orders（订单状态过滤）与 dim_products（品类/品牌维度）
        if "fact_order_items" in selected_table_names or "dim_products" in selected_table_names:
            selected_table_names.update(["fact_orders", "fact_order_items", "dim_products"])

        # 若涉及 A/B 实验任一表，则把 3 张实验表一并带上
        if any(t.startswith("ab_") for t in selected_table_names):
            selected_table_names.update(["ab_experiments", "ab_assignments", "ab_user_metrics"])

        ordered_tables = [self.schema_map[t] for t in self.schema_map if t in selected_table_names]
        selected_metrics = [m for m, _ in metric_hits]
        selected_fewshots = [fs for fs, _ in fewshot_hits]

        return {
            "tables": ordered_tables,
            "table_names": [t["table_name"] for t in ordered_tables],
            "metrics": selected_metrics,
            "few_shots": selected_fewshots,
            "formatted_schema": self._format_schemas(ordered_tables),
            "formatted_metrics": self._format_metrics(selected_metrics),
            "formatted_fewshots": self._format_fewshots(selected_fewshots, dialect),
            "encoder_mode": self.schema_encoder.mode,
        }

    @staticmethod
    def _format_schemas(tables: List[Dict[str, Any]]) -> str:
        blocks = []
        for t in tables:
            cols = "\n".join([f"  - {c['name']} ({c['type']}): {c['desc']}" for c in t["columns"]])
            fks = ", ".join(t["foreign_keys"]) if t.get("foreign_keys") else "无"
            blocks.append(
                f"表名: {t['table_name']}（{t['business_name']}）\n"
                f"说明: {t['description']}\n"
                f"主键: {t['primary_key']} | 外键: {fks}\n"
                f"字段列表:\n{cols}"
            )
        return "\n\n".join(blocks)

    @staticmethod
    def _format_metrics(metrics: List[Dict[str, Any]]) -> str:
        if not metrics:
            return "无"
        lines = []
        for m in metrics:
            lines.append(
                f"- 【{m['metric_name']}】定义：{m['definition']}\n"
                f"  标准公式：{m['formula']}\n"
                f"  ⚠️ 避坑提示：{m['pitfall_warning']}"
            )
        return "\n".join(lines)

    @staticmethod
    def _format_fewshots(few_shots: List[Dict[str, Any]], dialect: str) -> str:
        if not few_shots:
            return "无"
        sql_key = "sql_mysql" if dialect == "mysql" else "sql_sqlite"
        blocks = []
        for fs in few_shots:
            blocks.append(
                f"示例问题: {fs['question']}\n"
                f"标准 SQL ({dialect}): {fs[sql_key]}\n"
                f"口径要点: {fs['explanation']}"
            )
        return "\n\n".join(blocks)


_rag_singleton: Optional[EnterpriseSchemaRAG] = None


def get_schema_rag() -> EnterpriseSchemaRAG:
    global _rag_singleton
    if _rag_singleton is None:
        _rag_singleton = EnterpriseSchemaRAG()
    return _rag_singleton
