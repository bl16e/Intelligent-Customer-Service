"""订单数据访问层"""
from __future__ import annotations

import json
import logging
from typing import Any

from customer_service.exceptions import DataError

logger = logging.getLogger(__name__)


class OrderRepository:
    """从 orders.json 提供类型化订单/用户访问"""

    def __init__(self, order_file: str) -> None:
        try:
            with open(order_file, encoding="utf-8") as f:
                data = json.load(f)
            self._orders: dict[str, dict[str, Any]] = data.get("orders", {})
            self._users: dict[str, dict[str, Any]] = data.get("users", {})
            logger.info("加载订单数据: %d 条, 用户: %d 条", len(self._orders), len(self._users))
        except Exception as exc:
            raise DataError(f"加载订单数据失败: {exc}") from exc

    # ------------------------------------------------------------------
    def get_orders_by_user(self, user_id: str) -> list[dict[str, Any]]:
        return [
            {"order_id": oid, **order}
            for oid, order in self._orders.items()
            if order.get("user_id") == user_id
        ]

    def get_order_by_id(self, order_id: str) -> dict[str, Any] | None:
        order = self._orders.get(order_id)
        if order:
            return {"order_id": order_id, **order}
        return None

    def get_user(self, user_id: str) -> dict[str, Any] | None:
        return self._users.get(user_id)

    def find_order_for_query(self, user_id: str, query: str) -> dict[str, Any] | None:
        """根据查询文本找到最相关的订单（先按订单号匹配，再按日期，最后取最新）"""
        orders = self.get_orders_by_user(user_id)
        if not orders:
            return None
        if len(orders) == 1:
            return orders[0]

        for order in orders:
            if order["order_id"] in query:
                return order

        for order in orders:
            date_str = order.get("order_time", "").split()[0]
            if date_str and date_str in query:
                return order

        return sorted(orders, key=lambda x: x.get("order_time", ""), reverse=True)[0]
