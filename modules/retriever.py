import json
import jieba
import re
from rank_bm25 import BM25Okapi
from config import logger
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

class VectorRetriever:
    """基于向量的知识检索模块"""
    
    def __init__(self, product_db, policy_docs, order_db=None):
        # 加载向量模型
        self.model = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')  # 支持中文的多语言模型
        
        self.product_db = product_db.get('products', {})
        self.policy_docs = policy_docs
        self.order_db = order_db.get('orders', {}) if order_db else {}
        
        # 为产品生成向量表示
        self.product_texts = []
        self.product_ids = []
        self.product_vectors = []
        
        for pid, product in self.product_db.items():
            # 为每个产品创建描述文本
            text = f"{product['name']} {product['category']} 价格:{product['price']} "
            for k, v in product['specs'].items():
                text += f"{k}:{v} "
                
            self.product_texts.append(text)
            self.product_ids.append(pid)
        
        # 批量生成向量
        if self.product_texts:
            self.product_vectors = self.model.encode(self.product_texts)
        
        # 为政策文档生成向量
        self.policy_vectors = self.model.encode(list(policy_docs.values()))
        
        # 为订单生成向量
        if self.order_db:
            self.order_texts = []
            self.order_ids = []
            
            for oid, order in self.order_db.items():
                text = f"订单号{oid} 状态{order.get('status', '')} 用户ID{order.get('user_id', '')}"
                if 'tracking_number' in order:
                    text += f" 物流单号{order['tracking_number']}"
                self.order_texts.append(text)
                self.order_ids.append(oid)
            
            if self.order_texts:
                self.order_vectors = self.model.encode(self.order_texts)
    
    def retrieve_product(self, query, top_k=3):
        """
        检索相关商品信息
        Args:
            query: 查询文本
            top_k: 返回结果数量
        Returns:
            相关商品列表
        """
        if not self.product_vectors.size:
            return []
        
        # 生成查询向量
        query_vector = self.model.encode(query)
        
        # 计算余弦相似度
        similarities = cosine_similarity([query_vector], self.product_vectors)[0]
        
        # 获取top_k个结果
        top_indices = similarities.argsort()[-top_k:][::-1]
        results = []
        
        for idx in top_indices:
            if similarities[idx] > 0.3:  # 设置相似度阈值
                product_id = self.product_ids[idx]
                product = self.product_db[product_id]
                
                results.append({
                    'product': product,
                    'score': float(similarities[idx])
                })
        
        return results
    
    def retrieve_policy(self, query, threshold=0.3):
        """
        检索相关政策文档
        Args:
            query: 查询文本
            threshold: 相似度阈值
        Returns:
            相关政策文档
        """
        # 生成查询向量
        query_vector = self.model.encode(query)
        
        # 计算余弦相似度
        similarities = cosine_similarity([query_vector], self.policy_vectors)[0]
        
        # 获取超过阈值的所有结果
        relevant_docs = []
        for idx, sim in enumerate(similarities):
            if sim > threshold:
                policy_name = list(self.policy_docs.keys())[idx]
                policy_content = self.policy_docs[policy_name]
                relevant_docs.append({
                    'name': policy_name,
                    'doc': policy_content,
                    'score': float(sim)
                })
        
        return sorted(relevant_docs, key=lambda x: x['score'], reverse=True)
    
    def retrieve_order(self, query, user_id=None, top_k=3):
        """
        检索相关订单信息
        Args:
            query: 查询文本
            user_id: 用户ID，如果提供则只检索该用户的订单
            top_k: 返回结果数量
        Returns:
            相关订单列表
        """
        if not hasattr(self, 'order_vectors') or not self.order_vectors.size:
            return []
        
        # 生成查询向量
        query_vector = self.model.encode(query)
        
        # 计算余弦相似度
        similarities = cosine_similarity([query_vector], self.order_vectors)[0]
        
        # 获取top_k个结果
        top_indices = similarities.argsort()[-top_k:][::-1]
        results = []
        
        for idx in top_indices:
            if similarities[idx] > 0.3:  # 设置相似度阈值
                order_id = self.order_ids[idx]
                order = self.order_db[order_id]
                
                # 如果指定了用户ID，只返回该用户的订单
                if user_id and order.get('user_id') != user_id:
                    continue
                
                results.append({
                    'order': order,
                    'order_id': order_id,
                    'score': float(similarities[idx])
                })
        
        return results 