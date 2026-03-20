"""对话管理器（修复 B1-B3：正确 import、settings 路径、order_data 初始化）"""
from __future__ import annotations

import json
import logging
from datetime import datetime
from typing import Any

from customer_service.config import Settings
from customer_service.core.answer_generator import AnswerGenerator
from customer_service.core.intent_classifier import IntentClassifier
from customer_service.data.order_repository import OrderRepository
from customer_service.data.product_repository import ProductRepository
from customer_service.retrieval.retriever import VectorRetriever

logger = logging.getLogger(__name__)


class DialogManager:
    """主编排器：协调意图识别、RAG 检索、LLM 生成与对话历史"""

    def __init__(self, settings: Settings | None = None) -> None:
        if settings is None:
            from customer_service.config import get_settings
            settings = get_settings()
        self.settings = settings

        # 加载数据仓库
        self.product_repo = ProductRepository(settings.product_file)
        self.order_repo = OrderRepository(settings.order_file)

        # 加载政策文档
        with open(settings.policies_file, encoding="utf-8") as f:
            self.policy_docs: dict[str, str] = json.load(f)

        # 加载回复模板
        with open(settings.templates_file, encoding="utf-8") as f:
            self.response_templates: dict[str, list[str]] = json.load(f)

        # 初始化各组件（B1 修复：使用 VectorRetriever，B2 修复：使用 settings 路径）
        self.intent_classifier = IntentClassifier(
            model_path=settings.intent_model_path,
            bert_model_name=settings.bert_model_name,
        )
        self.retriever = VectorRetriever(
            product_db=self.product_repo.get_all() | {"products": self.product_repo.get_all()},
            policy_docs=self.policy_docs,
            order_db={"orders": {}},  # 订单检索通过 order_repo 完成
            model_name=settings.embedding_model_name,
            similarity_threshold=settings.vector_similarity_threshold,
        )
        self.generator = AnswerGenerator(settings.qwen_model_name)

        # B3 修复：order_data 在 __init__ 中初始化
        self._context_history: dict[str, list[dict[str, Any]]] = {}

        logger.info("DialogManager 初始化完成")

    # ------------------------------------------------------------------
    def handle_query(self, user_id: str, query: str) -> str:
        """处理用户查询，返回回复文本"""
        try:
            history = self._context_history.get(user_id, [])
            intent, confidence = self.intent_classifier.predict(query)
            logger.info("意图: %s (%.2f)", intent, confidence)

            context = self._build_context(query, intent, user_id)

            response = self.generator.generate(context, query, history)
            self._update_history(user_id, query, response)
            return response

        except Exception as exc:
            logger.exception("处理查询失败: %s", exc)
            return "抱歉，系统出现了一些问题，请稍后再试。"

    # ------------------------------------------------------------------
    def _build_context(self, query: str, intent: str, user_id: str) -> dict[str, Any]:
        context: dict[str, Any] = {
            "query": query,
            "intent": intent,
            "product_info": None,
            "policy_info": None,
            "order_info": None,
            "user_info": None,
        }

        if intent in ("产品咨询", "价格咨询"):
            products = self.retriever.retrieve_product(query)
            if products:
                context["product_info"] = products[0]["product"]

        elif intent in ("售后政策", "配送安装"):
            policies = self.retriever.retrieve_policy(query)
            if policies:
                context["policy_info"] = {"content": policies[0]["doc"]}

        elif intent == "订单查询" and user_id:
            order = self.order_repo.find_order_for_query(user_id, query)
            if order:
                context["order_info"] = order
                user_info = self.order_repo.get_user(user_id)
                if user_info:
                    context["user_info"] = user_info

        return context

    def _update_history(self, user_id: str, query: str, response: str) -> None:
        history = self._context_history.setdefault(user_id, [])
        if len(history) >= 5:
            history.pop(0)
        history.append({
            "query": query,
            "response": response,
            "timestamp": datetime.now().isoformat(),
        })
