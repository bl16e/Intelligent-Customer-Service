"""意图分类器训练脚本"""
from __future__ import annotations

import json
import logging
import os
import random
import sys

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from transformers import (
    BertForSequenceClassification,
    BertTokenizer,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
)

# 支持从项目根目录直接运行
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from src.customer_service.config import get_settings
from src.customer_service.core.intent_classifier import INTENT_LABELS

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def augment_data(data: list[dict]) -> list[dict]:
    augmented = list(data)
    prefixes = ["请问", "您好，", "我想知道", "能告诉我", "麻烦问一下"]
    suffixes = ["吗？", "可以吗？", "谢谢", "谢谢！"]
    for item in data:
        if item["intent"] == "其他":
            continue
        q = item["question"]
        if not any(q.startswith(p) for p in prefixes):
            augmented.append({"question": f"{random.choice(prefixes)}{q}", "intent": item["intent"]})
        if not any(q.endswith(s) for s in suffixes):
            augmented.append({"question": f"{q}{random.choice(suffixes)}", "intent": item["intent"]})
    logger.info("数据增强: %d → %d", len(data), len(augmented))
    return augmented


class IntentDataset(torch.utils.data.Dataset):
    def __init__(self, data: list[dict], tokenizer: BertTokenizer, label2id: dict) -> None:
        self.texts = [d["question"] for d in data]
        self.labels = [label2id[d["intent"]] for d in data]
        self.tokenizer = tokenizer

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict:
        enc = self.tokenizer(
            self.texts[idx], truncation=True,
            padding="max_length", max_length=128, return_tensors="pt",
        )
        item = {k: v.squeeze() for k, v in enc.items()}
        item["labels"] = torch.tensor(self.labels[idx])
        return item


def main() -> None:
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)

    settings = get_settings()

    with open(settings.training_data_file, encoding="utf-8") as f:
        raw_data = json.load(f)

    label2id = {label: i for i, label in enumerate(INTENT_LABELS)}
    id2label = {i: label for i, label in enumerate(INTENT_LABELS)}

    augmented = augment_data(raw_data)
    train_data, eval_data = train_test_split(
        augmented, test_size=0.2, random_state=42,
        stratify=[d["intent"] for d in augmented],
    )
    logger.info("训练集: %d, 验证集: %d", len(train_data), len(eval_data))

    tokenizer = BertTokenizer.from_pretrained(settings.bert_model_name)
    model = BertForSequenceClassification.from_pretrained(
        settings.bert_model_name, num_labels=len(INTENT_LABELS),
    )

    train_ds = IntentDataset(train_data, tokenizer, label2id)
    eval_ds = IntentDataset(eval_data, tokenizer, label2id)

    os.makedirs(settings.intent_model_path, exist_ok=True)

    training_args = TrainingArguments(
        output_dir=settings.intent_model_path,
        num_train_epochs=settings.epochs,
        per_device_train_batch_size=settings.batch_size,
        per_device_eval_batch_size=settings.batch_size,
        learning_rate=settings.learning_rate,
        warmup_steps=100,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        save_total_limit=2,
        logging_steps=10,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=3)],
    )

    logger.info("开始训练...")
    trainer.train()
    trainer.save_model(settings.intent_model_path)
    tokenizer.save_pretrained(settings.intent_model_path)
    logger.info("模型已保存至: %s", settings.intent_model_path)

    # 评估
    model.eval()
    preds, trues = [], []
    device = next(model.parameters()).device
    for item in eval_data:
        pred, _ = _predict(item["question"], tokenizer, model, id2label, device)
        preds.append(pred)
        trues.append(item["intent"])
    logger.info("\n%s", classification_report(trues, preds, target_names=INTENT_LABELS))


def _predict(text, tokenizer, model, id2label, device):
    inputs = tokenizer(text, return_tensors="pt", padding=True, truncation=True, max_length=128).to(device)
    with torch.no_grad():
        probs = torch.softmax(model(**inputs).logits, dim=1)
    pred_id = int(probs.argmax())
    return id2label[pred_id], float(probs.max())


if __name__ == "__main__":
    main()
