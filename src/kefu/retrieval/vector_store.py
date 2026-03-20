"""ChromaDB 向量存储封装"""
from __future__ import annotations

import logging
import re
from typing import Any

import chromadb
import jieba
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)

_STOPWORDS = frozenset([
    "的", "了", "是", "在", "我", "有", "和", "就", "不", "人", "都",
    "一", "一个", "上", "也", "很", "到", "说", "要", "去", "你", "会",
    "着", "没有", "看", "好", "自己", "这",
])


class VectorStore:
    """基于 ChromaDB 的向量存储，内置中文预处理"""

    def __init__(self, model_name: str = "paraphrase-multilingual-MiniLM-L12-v2") -> None:
        self.encoder = SentenceTransformer(model_name)
        self.client = chromadb.Client(Settings(allow_reset=True))
        self.collection = self.client.create_collection("knowledge_base")
        logger.info("VectorStore 初始化完成 (model=%s)", model_name)

    # ------------------------------------------------------------------
    def _preprocess(self, text: str) -> str:
        text = re.sub(r"[^\w\s]", " ", text)
        return " ".join(w for w in jieba.cut(text) if w not in _STOPWORDS)

    def add_documents(
        self,
        texts: list[str],
        metadata_list: list[dict[str, Any]] | None = None,
    ) -> None:
        if not texts:
            return
        processed = [self._preprocess(t) for t in texts]
        embeddings = self.encoder.encode(processed).tolist()

        if metadata_list is None:
            metadata_list = [{} for _ in texts]
        for i, (orig, proc) in enumerate(zip(texts, processed)):
            metadata_list[i]["original_text"] = orig
            metadata_list[i]["processed_text"] = proc

        self.collection.add(
            embeddings=embeddings,
            documents=texts,
            metadatas=metadata_list,
            ids=[str(i) for i in range(len(texts))],
        )

    def search(
        self,
        query: str,
        k: int = 3,
        threshold: float = 0.5,
        filter_dict: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        processed_query = self._preprocess(query)
        query_embedding = self.encoder.encode(processed_query).tolist()

        query_params: dict[str, Any] = {
            "query_embeddings": [query_embedding],
            "n_results": min(k * 2, 10),
        }
        if filter_dict:
            query_params["where"] = filter_dict

        results = self.collection.query(**query_params)

        output = []
        for doc, meta, distance in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            similarity = 1 - distance / 2
            if similarity >= threshold:
                output.append({"document": doc, "metadata": meta, "similarity": similarity})

        output.sort(key=lambda x: x["similarity"], reverse=True)
        return output[:k]
