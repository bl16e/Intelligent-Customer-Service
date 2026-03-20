"""产品数据访问层"""
from __future__ import annotations

import json
import logging
from typing import Any

from customer_service.exceptions import DataError

logger = logging.getLogger(__name__)


class ProductRepository:
    """从 products.json 提供类型化产品访问"""

    def __init__(self, product_file: str) -> None:
        try:
            with open(product_file, encoding="utf-8") as f:
                data = json.load(f)
            self._db: dict[str, dict[str, Any]] = data.get("products", {})
            logger.info("加载产品数据: %d 条", len(self._db))
        except Exception as exc:
            raise DataError(f"加载产品数据失败: {exc}") from exc

    # ------------------------------------------------------------------
    def get_all(self) -> dict[str, dict[str, Any]]:
        return self._db

    def get_by_id(self, product_id: str) -> dict[str, Any] | None:
        return self._db.get(product_id)

    def search_by_name(self, keyword: str) -> list[dict[str, Any]]:
        keyword_lower = keyword.lower()
        return [
            {"product_id": pid, **product}
            for pid, product in self._db.items()
            if keyword_lower in product.get("name", "").lower()
        ]
