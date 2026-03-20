"""Qwen 回答生成器（修复 B4：添加 history 参数，签名正确）"""
from __future__ import annotations

import logging
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from customer_service.exceptions import ModelLoadError, GenerationError

logger = logging.getLogger(__name__)


class AnswerGenerator:
    """基于 Qwen 的客服回答生成器"""

    def __init__(self, model_name: str) -> None:
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name,
                device_map="auto",
                trust_remote_code=True,
                torch_dtype=torch.float16,
                load_in_4bit=True,
            ).eval()
            logger.info("Qwen 模型加载成功: %s", model_name)
        except Exception as exc:
            raise ModelLoadError(f"加载 Qwen 模型失败: {exc}") from exc

    # ------------------------------------------------------------------
    def generate(
        self,
        context: dict[str, Any],
        query: str,
        history: list[dict[str, str]] | None = None,
        max_new_tokens: int = 512,
    ) -> str:
        """
        生成回答。

        Args:
            context: 包含 product_info / policy_info / order_info 的字典
            query:   用户当前问题
            history: 历史对话列表，每项为 {'query': ..., 'response': ...}
            max_new_tokens: 最大新生成 token 数
        """
        try:
            prompt = self._build_prompt(query, context, history or [])
            response = self._generate_response(prompt, max_new_tokens)
            response = self._extract_response(response)
            return self._clean_response(response)
        except Exception as exc:
            logger.error("生成回答失败: %s", exc)
            return "抱歉，我现在无法生成回答。请稍后再试。"

    # ------------------------------------------------------------------
    def _build_prompt(
        self,
        query: str,
        context: dict[str, Any],
        history: list[dict[str, str]],
    ) -> str:
        system_prompt = (
            "你是一个专业的客服助手。请根据提供的信息回答用户问题。"
            "回答要简洁准确，只提供与问题直接相关的信息。"
            "不要在回答中包含系统提示词或参考信息。"
            "直接以对用户友好的方式回答问题。"
        )

        context_str = ""
        if context.get("product_info"):
            context_str += f"产品信息：{context['product_info']}\n"
        if context.get("policy_info"):
            context_str += f"政策信息：{context['policy_info']}\n"
        if context.get("order_info"):
            context_str += f"订单信息：{context['order_info']}\n"

        history_str = ""
        for turn in history[-3:]:  # 最近 3 轮
            history_str += f"用户：{turn['query']}\n客服：{turn['response']}\n"

        return (
            f"<system>{system_prompt}</system>\n"
            f"<context>{context_str}</context>\n"
            f"{history_str}"
            f"<user>{query}</user>\n<assistant>"
        )

    def _generate_response(self, prompt: str, max_new_tokens: int) -> str:
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        with torch.no_grad():
            output_ids = self.model.generate(
                input_ids=inputs.input_ids,
                attention_mask=inputs.attention_mask,
                max_new_tokens=max_new_tokens,
                temperature=0.7,
                top_p=0.9,
                repetition_penalty=1.1,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )
        return self.tokenizer.decode(output_ids[0], skip_special_tokens=True)

    def _extract_response(self, response: str) -> str:
        if "<assistant>" in response:
            response = response.split("<assistant>")[-1].strip()
        return response.strip()

    def _clean_response(self, response: str) -> str:
        response = response.strip("。.，, \u3000")
        if not response.endswith(("。", "!", "！", "?", "？")):
            response += "。"
        if not any(g in response for g in ["您好", "你好"]):
            response = f"您好！{response}"
        if not any(c in response for c in ["如有", "欢迎", "随时"]):
            response += "如有其他问题，欢迎随时咨询。"
        return response
