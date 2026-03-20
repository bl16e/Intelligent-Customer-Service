"""CLI 对话客户端（替代旧版 chat.py）"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from src.customer_service.config import get_settings
from src.customer_service.core.dialog_manager import DialogManager


def main() -> None:
    settings = get_settings()
    print("正在初始化智能客服系统，请稍候...")
    dm = DialogManager(settings)

    user_id = input("请输入用户ID (默认 U001): ").strip() or "U001"
    print(f"\n[客服系统] 已就绪，用户: {user_id}")
    print("输入 'quit' 或 'exit' 退出\n")

    while True:
        try:
            query = input("用户: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n再见！")
            break

        if not query:
            continue
        if query.lower() in ("quit", "exit", "退出"):
            print("再见！")
            break

        response = dm.handle_query(user_id, query)
        print(f"客服: {response}\n")


if __name__ == "__main__":
    main()
