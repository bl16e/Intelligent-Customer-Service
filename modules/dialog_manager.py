from datetime import datetime
import logging
import random
from config import RESPONSE_TEMPLATES, PRODUCT_DB, POLICY_DOCS, QWEN_MODEL_NAME,ORDER_FILE
from modules.intent_classifier import IntentClassifier
from modules.retriever import EnhancedRetriever
from modules.qwen_answer_generator import QwenAnswerGenerator
import json

logger = logging.getLogger(__name__)

class DialogManager:
    """对话管理系统，负责协调各个模块并维护对话状态"""
    
    def __init__(self):
        """初始化对话管理器"""
        try:
            # 初始化各个组件
            self.intent_classifier = IntentClassifier()
            self.retriever = EnhancedRetriever(PRODUCT_DB, POLICY_DOCS)
            self.generator = QwenAnswerGenerator('./Qwen1.5-4B-Chat')
            # self.generator = QwenAnswerGenerator(QWEN_MODEL_NAME)
            
            # 加载响应模板
            self.response_templates = RESPONSE_TEMPLATES
            
            # 初始化对话历史
            self.context_history = {}
            
            logger.info("对话管理器初始化完成")
            
        except Exception as e:
            logger.error(f"初始化对话管理器失败: {str(e)}")
            raise
    
    def _load_order_data(self):
        """加载订单数据"""
        try:
            with open(ORDER_FILE, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception as e:
            logger.error(f"加载订单数据失败: {str(e)}")
            return {"orders": {}, "users": {}}
    
    def _get_user_orders(self, user_id):
        """获取用户订单列表"""
        user_orders = []
        for order_id, order in self.order_data['orders'].items():
            if order['user_id'] == user_id:
                order_info = order.copy()
                order_info['order_id'] = order_id
                user_orders.append(order_info)
        return user_orders
    
    def _find_order_by_query(self, user_id, query):
        """根据查询找到相关订单"""
        orders = self._get_user_orders(user_id)
        if not orders:
            return None
            
        # 如果只有一个订单，直接返回
        if len(orders) == 1:
            return orders[0]
            
        # 尝试从查询中提取订单号
        for order in orders:
            if order['order_id'] in query:
                return order
                
        # 尝试从查询中提取时间信息
        for order in orders:
            if order['order_time'].split()[0] in query:  # 匹配日期
                return order
                
        # 如果都没找到，返回最新的订单
        return sorted(orders, key=lambda x: x['order_time'], reverse=True)[0]
    
    def _enrich_context(self, query, intent, user_id=None):
        """根据意图和查询内容丰富上下文"""
        context = {
            "query": query,
            "intent": intent,
            "product_info": None,
            "policy_info": None,
            "order_info": None,
            "user_info": None
        }
        
        # 根据意图检索相关信息
        if intent in ["产品咨询", "价格咨询"]:
            products = self.retriever.retrieve_product(query)
            if products:
                context["product_info"] = products[0]['product']
                
        elif intent in ["售后政策", "配送安装"]:
            policies = self.retriever.retrieve_policy(query)
            if policies:
                context["policy_info"] = {
                    "content": policies[0]['doc']
                }
                
        elif intent == "订单查询" and user_id:
            order = self._find_order_by_query(user_id, query)
            if order:
                context["order_info"] = order
                # 添加用户信息
                user_info = self.order_data['users'].get(user_id)
                if user_info:
                    context["user_info"] = user_info
        
        return context
    
    def handle_query(self, user_id, query):
        """处理用户查询"""
        try:
            # 获取历史上下文
            history = self.context_history.get(user_id, [])
            
            # 分类查询意图
            intent, confidence = self.intent_classifier.predict(query)
            logger.info(f"查询意图分类：{intent}, 置信度：{confidence}")
            
            # 丰富上下文
            enriched_context = self._enrich_context(query, intent, user_id)
            
            try:
                # 使用生成模型生成回复
                response = self.generator.generate(enriched_context, query, history)
            except Exception as e:
                logger.error(f"生成回答失败: {str(e)}")
                response = "抱歉，我现在无法为您提供准确的回答。"
            
            # 更新对话历史
            self._update_context(user_id, query, response)
            
            return response
                
        except Exception as e:
            logger.exception(f"处理查询失败: {str(e)}")
            return "抱歉，系统出现了一些问题，请稍后再试。"
    
    def _update_context(self, user_id, query, response):
        """更新对话历史"""
        if user_id not in self.context_history:
            self.context_history[user_id] = []
            
        # 保持最近5轮对话
        if len(self.context_history[user_id]) >= 5:
            self.context_history[user_id].pop(0)
            
        self.context_history[user_id].append({
            'query': query,
            'response': response,
            'timestamp': datetime.now().isoformat()
        })