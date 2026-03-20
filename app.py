from flask import Flask, request, jsonify
from datetime import datetime
import os
import logging
from config import logger, QA_FILE, PRODUCT_FILE, ORDER_FILE, USE_QWEN

# 导入模块
from modules.dialog_manager import DialogManager

# 创建Flask应用
app = Flask(__name__)

# 全局变量
dialog_manager = None

# 系统模式设置
MODES = {
    "base": "基础模式", # 仅使用传统生成器
    "rag": "检索增强模式", # 仅使用RAG生成器
    "hybrid": "混合模式"  # 根据意图和内容智能选择
}

# 当前模式
CURRENT_MODE = "hybrid"

def initialize_system():
    """初始化系统"""
    global dialog_manager
    
    try:
        # 初始化对话管理器（内部会初始化所有需要的组件）
        dialog_manager = DialogManager()
        logger.info("系统初始化完成")
        
    except Exception as e:
        logger.exception(f"系统初始化失败: {str(e)}")
        raise

@app.route('/chat', methods=['POST'])
def chat_endpoint():
    """
    聊天服务接口
    请求格式：
    {
        "user_id": "用户ID",
        "query": "用户问题"
    }
    """
    try:
        data = request.json
        if not data:
            logger.error("请求数据为空")
            return jsonify({
                "status": "error",
                "message": "请求数据为空"
            }), 400
            
        user_id = data.get('user_id', 'default_user')
        query = data.get('query')
        
        # 参数验证
        if not query or not isinstance(query, str):
            logger.error(f"无效的查询参数: {query}")
            return jsonify({
                "status": "error",
                "message": "无效的查询参数"
            }), 400
        
        # 处理查询
        try:
            response = dialog_manager.handle_query(user_id, query)
            if not response:
                logger.error("生成回答为空")
                return jsonify({
                    "status": "error",
                    "message": "生成回答失败"
                }), 500
                
            return jsonify({
                "status": "success",
                "answer": response,
                "timestamp": datetime.now().isoformat()
            })
            
        except Exception as e:
            logger.exception(f"处理查询时出错: {str(e)}")
            return jsonify({
                "status": "error",
                "message": f"处理查询失败: {str(e)}"
            }), 500
        
    except Exception as e:
        logger.exception(f"处理请求失败: {str(e)}")
        return jsonify({
            "status": "error",
            "message": f"服务器内部错误: {str(e)}"
        }), 500

@app.route('/status', methods=['GET'])
def status_endpoint():
    """获取服务器状态"""
    try:
        return jsonify({
            "status": "running",
            "mode": MODES[CURRENT_MODE],
            "timestamp": datetime.now().isoformat()
        })
    except Exception as e:
        logger.exception(f"获取状态失败: {str(e)}")
        return jsonify({
            "status": "error",
            "message": f"获取状态失败: {str(e)}"
        }), 500

@app.route('/set_mode', methods=['POST'])
def set_mode_endpoint():
    """
    设置系统运行模式
    请求格式：
    {
        "mode": "base"|"rag"|"hybrid"
    }
    """
    global CURRENT_MODE
    
    try:
        data = request.json
        if not data:
            logger.error("请求数据为空")
            return jsonify({
                "success": False,
                "message": "请求数据为空"
            }), 400
            
        new_mode = data.get('mode', '').lower()
        
        # 验证模式是否有效
        if new_mode not in MODES:
            logger.error(f"无效的模式: {new_mode}")
            return jsonify({
                "success": False,
                "message": f"无效的模式。有效模式包括: {', '.join(MODES.keys())}"
            }), 400
            
        # 如果模式没有变化
        if new_mode == CURRENT_MODE:
            return jsonify({
                "success": True,
                "message": f"模式未变更，系统当前已在 {MODES[CURRENT_MODE]} 模式下运行"
            })
            
        try:
            # 更新模式
            prev_mode = CURRENT_MODE
            CURRENT_MODE = new_mode
            
            # 重新初始化对话管理器
            initialize_system()
            
            # 记录日志
            logger.info(f"系统模式由 {MODES[prev_mode]} 切换为 {MODES[CURRENT_MODE]}")
            
            return jsonify({
                "success": True,
                "message": f"系统模式已切换为 {MODES[CURRENT_MODE]}",
                "previous_mode": MODES[prev_mode],
                "current_mode": MODES[CURRENT_MODE]
            })
            
        except Exception as e:
            # 如果更新失败，回滚模式
            CURRENT_MODE = prev_mode
            logger.exception(f"更新对话管理器失败: {str(e)}")
            return jsonify({
                "success": False,
                "message": f"切换模式失败: {str(e)}"
            }), 500
        
    except Exception as e:
        logger.exception(f"设置模式失败: {str(e)}")
        return jsonify({
            "success": False,
            "message": f"设置模式失败: {str(e)}"
        }), 500

if __name__ == "__main__":
    try:
        # 初始化系统
        initialize_system()
        
        # 启动服务
        logger.info("启动客服系统服务...")
        app.run(host='0.0.0.0', port=5000, debug=True)
        
    except Exception as e:
        logger.exception(f"系统启动失败: {str(e)}")
        raise 