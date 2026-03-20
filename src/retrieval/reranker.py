"""BGE 重排序模块"""
from __future__ import annotations

import logging
from typing import Any

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from customer_service.exceptions import ModelLoadError

logger = logging.getLogger(__name__)


class Reranker:
    """使用 BGE-Reranker 对检索结果重排序"""

    def __init__(self, model_name: str = "BAAI/bge-reranker-base") -> None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModelForSequenceClassification.from_pretrained(model_name).to(device)
            self.model.eval()
            logger.info("BGE-Reranker 加载成功 (%s)", model_name)
        except Exception as exc:
            raise ModelLoadError(f"加载 BGE-Reranker 失败: {exc}") from exc

    def compute_score(self, query: str, doc: str) -> float:
        try:
            with torch.no_grad():
                inputs = self.tokenizer(
                    [query], [doc],
                    padding=True, truncation=True,
                    return_tensors="pt", max_length=512,
                ).to(self.device)
                scores = self.model(**inputs).logits
                return float(scores[0][1].cpu())
        except Exception as exc:
            logger.error("计算相关性分数失败: %s", exc)
            return 0.0

    def rerank(
        self,
        query: str,
        docs: list[dict[str, Any]],
        top_k: int | None = None,
    ) -> list[dict[str, Any]]:
        try:
            for doc in docs:
                rerank_score = self.compute_score(query, doc.get("document", ""))
                doc["rerank_score"] = rerank_score
                doc["final_score"] = (doc.get("similarity", 0.0) + rerank_score) / 2

            reranked = sorted(docs, key=lambda x: x["final_score"], reverse=True)
            return reranked[:top_k] if top_k else reranked
        except Exception as exc:
            logger.error("重排序失败: %s", exc)
            return docs
