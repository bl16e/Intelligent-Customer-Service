"""BERT 意图分类器（修复：统一 import，训练代码移至 scripts/）"""
from __future__ import annotations

import logging
import os
from typing import TYPE_CHECKING

import torch
from transformers import BertForSequenceClassification, BertTokenizer

from customer_service.exceptions import ModelLoadError

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)

INTENT_LABELS = [
    "产品咨询",
    "价格咨询",
    "订单查询",
    "售后政策",
    "配送安装",
    "其他",
]


class IntentClassifier:
    """基于 BERT 的意图分类器（仅推理；训练入口见 scripts/train_classifier.py）"""

    def __init__(self, model_path: str, bert_model_name: str = "bert-base-chinese") -> None:
        self.label2id = {label: i for i, label in enumerate(INTENT_LABELS)}
        self.id2label = {i: label for i, label in enumerate(INTENT_LABELS)}
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        try:
            if os.path.isdir(model_path) and os.listdir(model_path):
                self.tokenizer = BertTokenizer.from_pretrained(model_path)
                self.model = BertForSequenceClassification.from_pretrained(model_path).to(self.device)
                logger.info("加载已训练意图分类器: %s", model_path)
            else:
                self.tokenizer = BertTokenizer.from_pretrained(bert_model_name)
                self.model = BertForSequenceClassification.from_pretrained(
                    bert_model_name, num_labels=len(INTENT_LABELS)
                ).to(self.device)
                logger.warning("意图分类器未训练，使用预训练 BERT 权重，需先运行 scripts/train_classifier.py")
        except Exception as exc:
            raise ModelLoadError(f"初始化意图分类器失败: {exc}") from exc

        self.model.eval()

    def predict(self, text: str) -> tuple[str, float]:
        """返回 (intent_label, confidence)"""
        try:
            inputs = self.tokenizer(
                text, return_tensors="pt",
                padding=True, truncation=True, max_length=128,
            ).to(self.device)
            with torch.no_grad():
                logits = self.model(**inputs).logits
                probs = torch.softmax(logits, dim=1)
                pred_id = int(probs.argmax())
                confidence = float(probs.max())
            label = self.id2label[pred_id]
            logger.debug("意图: %s (%.2f)", label, confidence)
            return label, confidence
        except Exception as exc:
            logger.error("意图预测失败: %s", exc)
            return "其他", 0.0
