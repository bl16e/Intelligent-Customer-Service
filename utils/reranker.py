from typing import List, Dict, Union
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from config import logger, DEVICE

class Reranker:
    """使用BGE-Reranker对检索结果进行重排序"""
    
    def __init__(self, model_name="BAAI/bge-reranker-base", device=DEVICE):
        self.device = device
        try:
            # 加载模型和分词器
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModelForSequenceClassification.from_pretrained(model_name).to(device)
            self.model.eval()
            logger.info(f"BGE-Reranker加载成功")
        except Exception as e:
            logger.error(f"加载BGE-Reranker失败: {str(e)}")
            raise
            
    def compute_score(self, query: str, doc: str) -> float:
        """计算查询和文档的相关性分数"""
        try:
            with torch.no_grad():
                inputs = self.tokenizer(
                    [query], 
                    [doc], 
                    padding=True, 
                    truncation=True, 
                    return_tensors="pt",
                    max_length=512
                ).to(self.device)
                
                scores = self.model(**inputs).logits
                return float(scores[0][1].cpu())  # 返回正类的分数
        except Exception as e:
            logger.error(f"计算相关性分数失败: {str(e)}")
            return 0.0
            
    def rerank(self, query: str, docs: List[Dict[str, Union[str, float]]], top_k: int = None) -> List[Dict[str, Union[str, float]]]:
        """对检索结果进行重排序"""
        try:
            # 计算每个文档的相关性分数
            for doc in docs:
                score = self.compute_score(query, doc['document'])
                doc['rerank_score'] = score
                # 综合考虑原始分数和重排序分数
                doc['final_score'] = (doc.get('score', 0) + score) / 2
            
            # 按最终分数排序
            reranked_docs = sorted(docs, key=lambda x: x['final_score'], reverse=True)
            
            # 如果指定了top_k，则只返回前k个结果
            if top_k:
                reranked_docs = reranked_docs[:top_k]
                
            return reranked_docs
            
        except Exception as e:
            logger.error(f"重排序失败: {str(e)}")
            return docs  # 如果重排序失败，返回原始排序结果 