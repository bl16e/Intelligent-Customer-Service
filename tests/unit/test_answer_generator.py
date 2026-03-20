"""AnswerGenerator 单元测试（mock 模型）"""
from unittest.mock import MagicMock, patch
import torch
import pytest

from src.customer_service.core.answer_generator import AnswerGenerator


@pytest.fixture
def generator():
    with patch("src.customer_service.core.answer_generator.AutoTokenizer") as mock_tok_cls, \
         patch("src.customer_service.core.answer_generator.AutoModelForCausalLM") as mock_model_cls:

        mock_tok = MagicMock()
        mock_tok.return_value = {"input_ids": torch.zeros(1, 5, dtype=torch.long),
                                 "attention_mask": torch.ones(1, 5, dtype=torch.long)}
        mock_tok.decode.return_value = "<assistant>您好！这是测试回答。如有其他问题，欢迎随时咨询。"
        mock_tok.pad_token_id = 0
        mock_tok.eos_token_id = 1
        mock_tok_cls.from_pretrained.return_value = mock_tok

        mock_model = MagicMock()
        mock_model.device = "cpu"
        mock_model.generate.return_value = torch.zeros(1, 20, dtype=torch.long)
        mock_model_cls.from_pretrained.return_value = mock_model
        mock_model.eval.return_value = mock_model

        gen = AnswerGenerator(model_name="dummy-model")
        return gen


def test_generate_returns_string(generator):
    context = {"product_info": {"name": "测试手机", "price": 1999}}
    result = generator.generate(context, "这个手机多少钱？", history=[])
    assert isinstance(result, str)
    assert len(result) > 0


def test_generate_with_history(generator):
    history = [{"query": "你好", "response": "您好！"}]
    context = {}
    result = generator.generate(context, "可以退货吗？", history=history)
    assert isinstance(result, str)


def test_generate_handles_exception():
    with patch("src.customer_service.core.answer_generator.AutoTokenizer") as mock_tok_cls, \
         patch("src.customer_service.core.answer_generator.AutoModelForCausalLM") as mock_model_cls:

        mock_tok = MagicMock()
        mock_tok_cls.from_pretrained.return_value = mock_tok
        mock_model = MagicMock()
        mock_model_cls.from_pretrained.return_value = mock_model
        mock_model.eval.return_value = mock_model

        gen = AnswerGenerator(model_name="dummy")
        gen.model.generate.side_effect = RuntimeError("出错")
        result = gen.generate({}, "问题", [])
        assert "抱歉" in result
