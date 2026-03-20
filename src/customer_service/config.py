"""应用配置 — 使用 pydantic-settings 从环境变量 / .env 文件读取"""
from __future__ import annotations

import os
from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # 服务配置
    host: str = "0.0.0.0"
    port: int = 5000
    debug: bool = False
    default_mode: str = "hybrid"

    # 模型配置
    qwen_model_name: str = "Qwen/Qwen1.5-4B"
    bert_model_name: str = "bert-base-chinese"
    intent_model_path: str = "./model_weights/intent_classifier"
    embedding_model_name: str = "paraphrase-multilingual-MiniLM-L12-v2"
    reranker_model_name: str = "BAAI/bge-reranker-base"

    # 数据目录
    data_dir: str = "./data"

    # 检索参数
    vector_similarity_threshold: float = 0.3
    bm25_top_k: int = 5
    rerank_top_k: int = 3

    # 训练参数
    epochs: int = 3
    batch_size: int = 16
    learning_rate: float = 2e-5

    @property
    def product_file(self) -> str:
        return os.path.join(self.data_dir, "products.json")

    @property
    def order_file(self) -> str:
        return os.path.join(self.data_dir, "orders.json")

    @property
    def qa_file(self) -> str:
        return os.path.join(self.data_dir, "qa.json")

    @property
    def policies_file(self) -> str:
        return os.path.join(self.data_dir, "policies.json")

    @property
    def templates_file(self) -> str:
        return os.path.join(self.data_dir, "templates.json")

    @property
    def training_data_file(self) -> str:
        return os.path.join(self.data_dir, "training_data.json")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
