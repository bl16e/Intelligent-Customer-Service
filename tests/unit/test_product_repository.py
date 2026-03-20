"""ProductRepository 单元测试"""
import pytest
from src.customer_service.data.product_repository import ProductRepository


def test_get_all(settings):
    repo = ProductRepository(settings.product_file)
    products = repo.get_all()
    assert "P001" in products


def test_get_by_id(settings):
    repo = ProductRepository(settings.product_file)
    p = repo.get_by_id("P001")
    assert p is not None
    assert p["name"] == "测试手机"


def test_get_by_id_missing(settings):
    repo = ProductRepository(settings.product_file)
    assert repo.get_by_id("UNKNOWN") is None


def test_search_by_name(settings):
    repo = ProductRepository(settings.product_file)
    results = repo.search_by_name("手机")
    assert len(results) >= 1
