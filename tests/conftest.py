"""pytest fixtures"""
from __future__ import annotations

import json
import pytest

from customer_serviceomer_service.config import Settings


@pytest.fixture
def settings(tmp_path):
    # 准备临时数据文件
    products = {"products": {
        "P001": {
            "name": "测试手机",
            "category": "手机",
            "price": 1999,
            "specs": {"屏幕": "6.5英寸", "电池": "4000mAh"},
            "stock": 10,
        }
    }}
    orders = {
        "orders": {
            "O001": {
                "user_id": "U001",
                "order_time": "2024-03-15 10:00:00",
                "status": "已发货",
                "tracking_number": "SF0000001",
                "products": [{"product_id": "P001", "quantity": 1, "price": 1999}],
                "total_amount": 1999,
                "shipping_address": "北京市xxx",
                "estimated_delivery": "2024-03-17",
            }
        },
        "users": {
            "U001": {
                "name": "测试用户",
                "phone": "13800000000",
                "vip_level": "普通会员",
            }
        },
    }
    policies = {
        "退货政策": "7天无理由退货。",
        "保修政策": "手机1年保修。",
    }
    templates = {
        "greeting": ["您好！请问有什么可以帮您？"],
        "unknown": ["抱歉，我没有理解您的问题。"],
    }
    training_data = [
        {"question": "这个多少钱？", "intent": "价格咨询"},
        {"question": "可以退货吗？", "intent": "售后政策"},
    ]

    (tmp_path / "products.json").write_text(json.dumps(products, ensure_ascii=False), encoding="utf-8")
    (tmp_path / "orders.json").write_text(json.dumps(orders, ensure_ascii=False), encoding="utf-8")
    (tmp_path / "policies.json").write_text(json.dumps(policies, ensure_ascii=False), encoding="utf-8")
    (tmp_path / "templates.json").write_text(json.dumps(templates, ensure_ascii=False), encoding="utf-8")
    (tmp_path / "training_data.json").write_text(json.dumps(training_data, ensure_ascii=False), encoding="utf-8")

    return Settings(
        data_dir=str(tmp_path),
        intent_model_path=str(tmp_path / "intent_model"),
        debug=True,
    )
