"""Flask Blueprint：/chat  /status  /set_mode"""
from __future__ import annotations

import logging
from datetime import datetime

from flask import Blueprint, current_app, jsonify, request

from customer_service.api.schemas import ChatRequest, SetModeRequest

logger = logging.getLogger(__name__)

bp = Blueprint("api", __name__)

MODES: dict[str, str] = {
    "base": "基础模式",
    "rag": "检索增强模式",
    "hybrid": "混合模式",
}


def _dialog_manager():
    return current_app.extensions["dialog_manager"]


def _get_mode() -> str:
    return current_app.extensions.get("current_mode", "hybrid")


def _set_mode(mode: str) -> None:
    current_app.extensions["current_mode"] = mode


# ------------------------------------------------------------------
@bp.route("/chat", methods=["POST"])
def chat_endpoint():
    try:
        data = request.get_json(silent=True) or {}
        req = ChatRequest(**data)
    except Exception as exc:
        return jsonify({"status": "error", "message": str(exc)}), 400

    try:
        response = _dialog_manager().handle_query(req.user_id, req.query)
        if not response:
            return jsonify({"status": "error", "message": "生成回答失败"}), 500
        return jsonify({
            "status": "success",
            "answer": response,
            "timestamp": datetime.now().isoformat(),
        })
    except Exception as exc:
        logger.exception("处理查询失败: %s", exc)
        return jsonify({"status": "error", "message": str(exc)}), 500


@bp.route("/status", methods=["GET"])
def status_endpoint():
    return jsonify({
        "status": "running",
        "mode": MODES.get(_get_mode(), _get_mode()),
        "timestamp": datetime.now().isoformat(),
    })


@bp.route("/set_mode", methods=["POST"])
def set_mode_endpoint():
    try:
        data = request.get_json(silent=True) or {}
        req = SetModeRequest(**data)
    except Exception as exc:
        return jsonify({"success": False, "message": str(exc)}), 400

    new_mode = req.mode.lower()
    if new_mode not in MODES:
        return jsonify({
            "success": False,
            "message": f"无效的模式，有效值: {', '.join(MODES)}",
        }), 400

    prev_mode = _get_mode()
    if new_mode == prev_mode:
        return jsonify({
            "success": True,
            "message": f"模式未变更，当前已是 {MODES[prev_mode]}",
        })

    _set_mode(new_mode)
    logger.info("模式切换: %s → %s", MODES[prev_mode], MODES[new_mode])
    return jsonify({
        "success": True,
        "message": f"已切换为 {MODES[new_mode]}",
        "previous_mode": MODES[prev_mode],
        "current_mode": MODES[new_mode],
    })
