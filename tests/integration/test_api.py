"""API 集成测试（mock DialogManager）"""
from unittest.mock import MagicMock, patch
import pytest
from flask import Flask

from src.customer_service.api.routes import bp


@pytest.fixture
def app(settings):
    flask_app = Flask(__name__)
    mock_dm = MagicMock()
    mock_dm.handle_query.return_value = "您好！这是测试回复。如有其他问题，欢迎随时咨询。"
    flask_app.extensions["dialog_manager"] = mock_dm
    flask_app.extensions["current_mode"] = "hybrid"
    flask_app.register_blueprint(bp)
    return flask_app


@pytest.fixture
def client(app):
    return app.test_client()


def test_chat_success(client):
    resp = client.post("/chat", json={"user_id": "U001", "query": "这个手机多少钱？"})
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["status"] == "success"
    assert "answer" in data


def test_chat_empty_query(client):
    resp = client.post("/chat", json={"user_id": "U001", "query": ""})
    assert resp.status_code == 400


def test_chat_missing_query(client):
    resp = client.post("/chat", json={"user_id": "U001"})
    assert resp.status_code == 400


def test_status(client):
    resp = client.get("/status")
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["status"] == "running"
    assert "mode" in data


def test_set_mode_valid(client):
    resp = client.post("/set_mode", json={"mode": "rag"})
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["success"] is True


def test_set_mode_invalid(client):
    resp = client.post("/set_mode", json={"mode": "invalid_mode"})
    assert resp.status_code == 400
    data = resp.get_json()
    assert data["success"] is False
