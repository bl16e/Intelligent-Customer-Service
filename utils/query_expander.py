from typing import List
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from config import logger, DEVICE

class QueryExpander:
    """使用大模型扩展查询，提高召回率"""
    
    def __init__(self, model_name="Qwen/Qwen1.5-4B", device=DEVICE):
        self.device = device
        try:
            # 加载模型和分词器
            self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name,
                device_map="auto",
                trust_remote_code=True,
                torch_dtype=torch.float16
            ).eval()
            logger.info(f"查询扩展器加载成功")
        except Exception as e:
            logger.error(f"加载查询扩展器失败: {str(e)}")
            raise
            
    def expand_query(self, query: str, max_length: int = 100) -> List[str]:
        """扩展查询"""
        try:
            # 构建提示模板
            prompt = f"""请帮我扩展以下查询，生成3个相关的查询。要求：
1. 保持原始查询的核心意图
2. 使用不同的表达方式
3. 考虑同义词和相关概念
4. 每行一个查询，不要编号

原始查询：{query}

扩展查询："""

            # 生成扩展查询
            response, _ = self.model.chat(
                self.tokenizer,
                prompt,
                history=None,
                max_length=max_length,
                temperature=0.7,
                top_p=0.9,
                repetition_penalty=1.2,
                do_sample=True
            )
            
            # 处理生成的结果
            expanded_queries = []
            for line in response.strip().split('\n'):
                line = line.strip()
                if line and line != query and not line.startswith(('1.', '2.', '3.', '-', '•')):
                    expanded_queries.append(line)
                    
            # 确保至少返回原始查询
            if not expanded_queries:
                expanded_queries = [query]
            elif query not in expanded_queries:
                expanded_queries.append(query)
                
            return expanded_queries
            
        except Exception as e:
            logger.error(f"扩展查询失败: {str(e)}")
            return [query]  # 如果扩展失败，返回原始查询 