"""混合检索器：向量检索（sentence-transformers）+ BM25 稀疏检索 + 可选重排序"""
from __future__ import annotations

import logging
from typing import Any

import jieba
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

logger = logging.getLogger(__name__)


class VectorRetriever:
    """基于 sentence-transformers 的密集向量检索"""

    def __init__(
        self,
        product_db: dict[str, Any],
        policy_docs: dict[str, str],
        order_db: dict[str, Any] | None = None,
        model_name: str = "paraphrase-multilingual-MiniLM-L12-v2",
        similarity_threshold: float = 0.3,
    ) -> None:
        self.model = SentenceTransformer(model_name)
        self.threshold = similarity_threshold

        self._products = product_db.get("products", {})
        self._policies = policy_docs
        self._orders = order_db.get("orders", {}) if order_db else {}

        # 产品向量
        self._product_texts: list[str] = []
        self._product_ids: list[str] = []
        for pid, p in self._products.items():
            text = f"{p['name']} {p['category']} 价格:{p['price']} "
            for k, v in p.get("specs", {}).items():
                text += f"{k}:{v} "
            self._product_texts.append(text)
            self._product_ids.append(pid)

        self._product_vectors: np.ndarray = (
            self.model.encode(self._product_texts) if self._product_texts else np.array([])
        )

        # 政策向量
        self._policy_keys = list(self._policies.keys())
        self._policy_vectors: np.ndarray = (
            self.model.encode(list(self._policies.values()))
            if self._policies
            else np.array([])
        )

        # 订单向量
        self._order_texts: list[str] = []
        self._order_ids: list[str] = []
        if self._orders:
            for oid, o in self._orders.items():
                text = f"订单号{oid} 状态{o.get('status','')} 用户ID{o.get('user_id','')}"
                if "tracking_number" in o:
                    text += f" 物流单号{o['tracking_number']}"
                self._order_texts.append(text)
                self._order_ids.append(oid)
        self._order_vectors: np.ndarray = (
            self.model.encode(self._order_texts) if self._order_texts else np.array([])
        )
        logger.info("VectorRetriever 初始化完成")

    def retrieve_product(self, query: str, top_k: int = 3) -> list[dict[str, Any]]:
        if not self._product_vectors.size:
            return []
        qv = self.model.encode(query)
        sims = cosine_similarity([qv], self._product_vectors)[0]
        indices = sims.argsort()[-top_k:][::-1]
        return [
            {"product": self._products[self._product_ids[i]], "score": float(sims[i])}
            for i in indices
            if sims[i] > self.threshold
        ]

    def retrieve_policy(self, query: str) -> list[dict[str, Any]]:
        if not self._policy_vectors.size:
            return []
        qv = self.model.encode(query)
        sims = cosine_similarity([qv], self._policy_vectors)[0]
        results = [
            {"name": self._policy_keys[i], "doc": self._policies[self._policy_keys[i]], "score": float(sims[i])}
            for i in range(len(sims))
            if sims[i] > self.threshold
        ]
        return sorted(results, key=lambda x: x["score"], reverse=True)

    def retrieve_order(self, query: str, user_id: str | None = None, top_k: int = 3) -> list[dict[str, Any]]:
        if not self._order_vectors.size:
            return []
        qv = self.model.encode(query)
        sims = cosine_similarity([qv], self._order_vectors)[0]
        indices = sims.argsort()[-top_k:][::-1]
        results = []
        for i in indices:
            if sims[i] <= self.threshold:
                continue
            oid = self._order_ids[i]
            order = self._orders[oid]
            if user_id and order.get("user_id") != user_id:
                continue
            results.append({"order": order, "order_id": oid, "score": float(sims[i])})
        return results


class BM25Retriever:
    """BM25 稀疏检索，适合精确关键词匹配"""

    def __init__(self, documents: list[str]) -> None:
        tokenized = [list(jieba.cut(doc)) for doc in documents]
        self.bm25 = BM25Okapi(tokenized)
        self.documents = documents

    def retrieve(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        tokens = list(jieba.cut(query))
        scores = self.bm25.get_scores(tokens)
        indices = scores.argsort()[-top_k:][::-1]
        return [
            {"document": self.documents[i], "score": float(scores[i])}
            for i in indices
            if scores[i] > 0
        ]
