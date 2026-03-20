import os
import torch
import random
import numpy as np
import logging
from transformers import (
    pipeline, TrainingArguments, Trainer, AutoTokenizer, AutoModelForSequenceClassification, 
    EarlyStoppingCallback, BertTokenizer, BertForSequenceClassification
)
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from config import logger, DEVICE, INTENT_LABELS, INTENT_MODEL_PATH, BERT_MODEL_NAME
from data.training_data import TRAINING_DATA

logger = logging.getLogger(__name__)

class IntentClassifier:
    """基于BERT的意图分类器"""
    
    def __init__(self):
        """初始化分类器"""
        try:
            if os.path.exists(INTENT_MODEL_PATH):
                # 如果存在已训练的模型，加载它
                self.tokenizer = BertTokenizer.from_pretrained(INTENT_MODEL_PATH)
                self.model = BertForSequenceClassification.from_pretrained(
                    INTENT_MODEL_PATH
                ).to(DEVICE)
                logger.info("成功加载已训练的意图分类器模型")
            else:
                # 否则加载预训练模型
                self.tokenizer = BertTokenizer.from_pretrained('bert-base-chinese')
                self.model = BertForSequenceClassification.from_pretrained(
                    'bert-base-chinese',
                    num_labels=len(INTENT_LABELS)
                ).to(DEVICE)
                logger.info("加载预训练模型完成，需要进行训练")
            
            # 创建标签映射
            self.label2id = {label: i for i, label in enumerate(INTENT_LABELS)}
            self.id2label = {i: label for i, label in enumerate(INTENT_LABELS)}
            
        except Exception as e:
            logger.error(f"初始化意图分类器失败: {str(e)}")
            raise
    
    def predict(self, text):
        """预测文本的意图"""
        try:
            # 对输入文本进行编码
            inputs = self.tokenizer(
                text,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=128
            ).to(DEVICE)
            
            # 进行预测
            with torch.no_grad():
                outputs = self.model(**inputs)
                predictions = torch.softmax(outputs.logits, dim=1)
                predicted_label_id = predictions.argmax().item()
                confidence = predictions.max().item()
            
            # 获取预测的标签
            predicted_label = self.id2label[predicted_label_id]
            logger.debug(f"意图分类结果: {predicted_label}, 置信度: {confidence:.2f}")
            
            return predicted_label, confidence
            
        except Exception as e:
            logger.error(f"意图预测失败: {str(e)}")
            return "其他", 0.0
    
    def _augment_data(self, train_data):
        """数据增强，生成更多训练样本"""
        augmented_data = train_data.copy()
        
        # 基本数据增强策略
        for item in train_data:
            question = item['question']
            intent = item['intent']
            
            # 跳过'其他'意图，避免过多的'其他'样本
            if intent == '其他':
                continue
                
            # 1. 添加前缀
            prefixes = ["请问", "您好，", "我想知道", "能告诉我", "麻烦问一下"]
            if not any(question.startswith(p) for p in prefixes):
                new_question = f"{random.choice(prefixes)}{question}"
                augmented_data.append({
                    'question': new_question,
                    'intent': intent
                })
            
            # 2. 添加后缀
            suffixes = ["吗？", "可以吗？", "谢谢", "谢谢！"]
            if not any(question.endswith(s) for s in suffixes):
                new_question = f"{question}{random.choice(suffixes)}"
                augmented_data.append({
                    'question': new_question,
                    'intent': intent
                })
        
        logger.info(f"数据增强: 原始数据 {len(train_data)} 条，增强后 {len(augmented_data)} 条")
        return augmented_data
    
    def evaluate(self, eval_dataset):
        """评估模型性能"""
        self.model.eval()
        predictions = []
        true_labels = []
        
        with torch.no_grad():
            for item in eval_dataset:
                text = item['question']
                true_label = item['intent']
                
                pred_label, _ = self.predict(text)
                
                predictions.append(pred_label)
                true_labels.append(true_label)
        
        # 计算评估指标
        report = classification_report(true_labels, predictions, target_names=INTENT_LABELS)
        logger.info(f"评估报告:\n{report}")
        return report
    
    def train(self, train_data=None, epochs=20, batch_size=16, learning_rate=2e-5):
        """
        训练意图分类器
        Args:
            train_data: 训练数据列表，如果为None则使用默认数据集
            epochs: 训练轮数
            batch_size: 批次大小
            learning_rate: 学习率
        """
        if train_data is None:
            train_data = TRAINING_DATA
            logger.info("使用默认训练数据集")
        
        # 数据增强
        augmented_data = self._augment_data(train_data)
        
        # 划分训练集和测试集
        train_data, eval_data = train_test_split(
            augmented_data, 
            test_size=0.2, 
            random_state=42,
            stratify=[item['intent'] for item in augmented_data]
        )
        
        logger.info(f"训练集大小: {len(train_data)}, 测试集大小: {len(eval_data)}")
        
        # 准备数据集
        class IntentDataset(torch.utils.data.Dataset):
            def __init__(self, data, tokenizer, label2id):
                self.texts = [item['question'] for item in data]
                self.labels = [label2id[item['intent']] for item in data]
                self.tokenizer = tokenizer
                
            def __getitem__(self, idx):
                encodings = self.tokenizer(
                    self.texts[idx], 
                    truncation=True, 
                    padding='max_length',
                    max_length=128,
                    return_tensors="pt"
                )
                item = {key: val.squeeze() for key, val in encodings.items()}
                item['labels'] = torch.tensor(self.labels[idx])
                return item

            def __len__(self):
                return len(self.labels)
        
        # 创建数据集
        train_dataset = IntentDataset(train_data, self.tokenizer, self.label2id)
        eval_dataset = IntentDataset(eval_data, self.tokenizer, self.label2id)
        
        # 确保模型目录存在
        os.makedirs(os.path.dirname(INTENT_MODEL_PATH), exist_ok=True)
        
        # 定义训练参数
        training_args = TrainingArguments(
            output_dir=INTENT_MODEL_PATH,
            num_train_epochs=epochs,
            per_device_train_batch_size=batch_size,
            per_device_eval_batch_size=batch_size,
            learning_rate=learning_rate,
            warmup_steps=100,
            weight_decay=0.01,
            logging_dir=os.path.join(INTENT_MODEL_PATH, "logs"),
            logging_steps=10,
            evaluation_strategy="epoch",
            save_strategy="epoch",
            load_best_model_at_end=True,
            metric_for_best_model="eval_loss",
            greater_is_better=False,
            save_total_limit=2,
        )
        
        # 定义训练器
        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            callbacks=[EarlyStoppingCallback(early_stopping_patience=3)]
        )
        
        # 训练模型
        logger.info("开始训练模型...")
        trainer.train()
        
        # 保存最佳模型
        trainer.save_model(INTENT_MODEL_PATH)
        self.tokenizer.save_pretrained(INTENT_MODEL_PATH)
        
        # 评估模型
        logger.info("评估模型性能...")
        self.evaluate(eval_data)
        
        logger.info(f"模型训练完成并保存到: {INTENT_MODEL_PATH}")

if __name__ == "__main__":
    # 设置随机种子
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    
    # 创建分类器实例
    classifier = IntentClassifier()
    
    # 训练模型
    classifier.train()
    
    # 测试一些样例
    test_questions = [
        "这个产品多少钱？",
        "订单什么时候到？",
        "可以退货吗？",
        "产品的质量怎么样？",
        "安装费用是多少？"
    ]
    
    print("\n测试预测结果：")
    for question in test_questions:
        intent, confidence = classifier.predict(question)
        print(f"问题: {question}")
        # print(question)
        print(f"预测意图: {intent}, 置信度: {confidence:.2f}\n")