"""LLM 查询扩展模块"""
from __future__ import annotations

import logging

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

logger = logging.getLogger(__name__)


class QueryExpander:
    """使用大模型扩展查询，提高召回率"""

    def __init__(self, model_name: str = "Qwen/Qwen1.5-4B") -> None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name,
                device_map="auto",
                trust_remote_code=True,
                torch_dtype=torch.float16,
            ).eval()
            logger.info("QueryExpander 加载成功 (%s)", model_name)
        except Exception as exc:
            logger.error("加载 QueryExpander 失败: %s", exc)
            raise

    def expand_query(self, query: str, max_length: int = 100) -> list[str]:
        """扩展查询，返回包含原始查询在内的列表"""
        try:
            prompt = (
                f"请帮我扩展以下查询，生成3个相关的查询。要求：\n"
                f"1. 保持原始查询的核心意图\n2. 使用不同的表达方式\n"
                f"3. 考虑同义词和相关概念\n4. 每行一个查询，不要编号\n\n"
                f"原始查询：{query}\n\n扩展查询："
            )
            response, _ = self.model.chat(
                self.tokenizer, prompt, history=None,
                max_length=max_length, temperature=0.7,
                top_p=0.9, repetition_penalty=1.2, do_sample=True,
            )
            expanded = []
            for line in response.strip().split("\n"):
                line = line.strip()
                if line and line != query and not line.startswith(("1.", "2.", "3.", "-", "•")):
                    expanded.append(line)
            if not expanded:
                return [query]
            if query not in expanded:
                expanded.append(query)
            return expanded
        except Exception as exc:
            logger.error("扩展查询失败: %s", exc)
            return [query]
