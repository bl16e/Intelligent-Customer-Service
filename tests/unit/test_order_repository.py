"""OrderRepository 单元测试"""
import pytest
from src.customer_service.data.order_repository import OrderRepository


def test_get_orders_by_user(settings):
    repo = OrderRepository(settings.order_file)
    orders = repo.get_orders_by_user("U001")
    assert len(orders) == 1
    assert orders[0]["order_id"] == "O001"


def test_get_order_by_id(settings):
    repo = OrderRepository(settings.order_file)
    order = repo.get_order_by_id("O001")
    assert order is not None
    assert order["status"] == "已发货"


def test_get_user(settings):
    repo = OrderRepository(settings.order_file)
    user = repo.get_user("U001")
    assert user is not None
    assert user["name"] == "测试用户"


def test_find_order_for_query_by_id(settings):
    repo = OrderRepository(settings.order_file)
    order = repo.find_order_for_query("U001", "我的O001订单到了吗")
    assert order is not None
    assert order["order_id"] == "O001"
