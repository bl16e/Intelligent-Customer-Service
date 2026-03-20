"""IntentClassifier 单元测试（mock 模型，无需 GPU）"""
from unittest.mock import MagicMock, patch
import torch
import pytest

from src.customer_service.core.intent_classifier import IntentClassifier, INTENT_LABELS


@pytest.fixture
def classifier(settings, tmp_path):
    with patch("src.customer_service.core.intent_classifier.BertTokenizer") as mock_tok_cls, \
         patch("src.customer_service.core.intent_classifier.BertForSequenceClassification") as mock_model_cls:

        mock_tok = MagicMock()
        mock_tok_cls.from_pretrained.return_value = mock_tok

        mock_model = MagicMock()
        mock_model_cls.from_pretrained.return_value = mock_model
        mock_model.to.return_value = mock_model
        mock_model.eval.return_value = mock_model

        # 模拟 forward 输出：第 0 类概率最高
        logits = torch.zeros(1, len(INTENT_LABELS))
        logits[0, 0] = 10.0
        mock_output = MagicMock()
        mock_output.logits = logits
        mock_model.return_value = mock_output

        # tokenizer 返回可以 .to() 的字典
        mock_tok.return_value = {"input_ids": torch.zeros(1, 10, dtype=torch.long)}

        clf = IntentClassifier(model_path=str(tmp_path / "nonexistent"))
        return clf


def test_predict_returns_label_and_confidence(classifier):
    label, conf = classifier.predict("这个产品多少钱？")
    assert label in INTENT_LABELS
    assert 0.0 <= conf <= 1.0


def test_predict_returns_other_on_error(settings, tmp_path):
    with patch("customer_service.core.intent_classifier.BertTokenizer") as mock_tok_cls, \
         patch("customer_service.core.intent_classifier.BertForSequenceClassification") as mock_model_cls:

        mock_tok = MagicMock()
        mock_tok_cls.from_pretrained.return_value = mock_tok
        mock_model = MagicMock()
        mock_model_cls.from_pretrained.return_value = mock_model
        mock_model.to.return_value = mock_model
        mock_model.eval.return_value = mock_model
        mock_model.side_effect = RuntimeError("模型出错")

        clf = IntentClassifier(model_path=str(tmp_path / "nonexistent"))
        clf.model.side_effect = RuntimeError("出错")
        label, conf = clf.predict("测试")
        assert label == "其他"
        assert conf == 0.0
