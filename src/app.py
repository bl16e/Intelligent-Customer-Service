"""Flask 应用工厂"""
from __future__ import annotations

from flask import Flask

from src.customer_service.api.routes import bp
from src.customer_service.config import Settings


def create_app(settings: Settings | None = None) -> Flask:
    """创建并配置 Flask 应用"""
    if settings is None:
        from src.customer_service.config import get_settings
        settings = get_settings()

    app = Flask(__name__)
    app.config["SETTINGS"] = settings

    # 延迟初始化 DialogManager（避免在单元测试中加载大模型）
    from src.customer_service.core.dialog_manager import DialogManager
    dm = DialogManager(settings)
    app.extensions["dialog_manager"] = dm
    app.extensions["current_mode"] = settings.default_mode

    app.register_blueprint(bp)
    return app
