from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.config import Settings
import re
import jieba

class VectorStore:
    def __init__(self):
        self.encoder = SentenceTransformer('all-MiniLM-L6-v2')
        self.client = chromadb.Client(Settings(allow_reset=True))
        self.collection = self.client.create_collection("knowledge_base")
        
        # 添加停用词列表
        self.stopwords = set(['的', '了', '是', '在', '我', '有', '和', '就', '不', '人', '都', '一', '一个', '上', '也', '很', '到', '说', '要', '去', '你', '会', '着', '没有', '看', '好', '自己', '这'])
    
    def preprocess_text(self, text):
        """预处理文本，去除停用词和标点符号"""
        # 移除标点符号
        text = re.sub(r'[^\w\s]', ' ', text)
        # 分词并去除停用词
        words = jieba.cut(text)
        return ' '.join(w for w in words if w not in self.stopwords)
    
    def add_documents(self, texts, metadata_list=None):
        # 预处理文本
        processed_texts = [self.preprocess_text(text) for text in texts]
        # 生成嵌入向量
        embeddings = self.encoder.encode(processed_texts).tolist()
        
        # 添加原始文本和处理后的文本到元数据
        if metadata_list is None:
            metadata_list = [{}] * len(texts)
        for i, (orig_text, proc_text) in enumerate(zip(texts, processed_texts)):
            metadata_list[i]['original_text'] = orig_text
            metadata_list[i]['processed_text'] = proc_text
        
        self.collection.add(
            embeddings=embeddings,
            documents=texts,
            metadatas=metadata_list,
            ids=[str(i) for i in range(len(texts))]
        )
    
    def search(self, query, k=3, threshold=0.5, filter_dict=None):
        """
        增强的检索功能
        Args:
            query: 查询文本
            k: 返回结果数量
            threshold: 相似度阈值
            filter_dict: 元数据过滤条件
        Returns:
            检索结果列表
        """
        # 预处理查询文本
        processed_query = self.preprocess_text(query)
        query_embedding = self.encoder.encode(processed_query).tolist()
        
        # 构建查询参数
        query_params = {
            "query_embeddings": [query_embedding],
            "n_results": min(k * 2, 10),  # 获取更多结果用于后处理
        }
        
        # 添加过滤条件
        if filter_dict:
            where = {}
            for key, value in filter_dict.items():
                where[key] = value
            query_params["where"] = where
        
        # 执行检索
        results = self.collection.query(**query_params)
        
        # 后处理结果
        processed_results = []
        for i, (doc, metadata, distance) in enumerate(zip(
            results['documents'][0],
            results['metadatas'][0],
            results['distances'][0]
        )):
            # 计算相似度分数 (1 - 归一化距离)
            similarity = 1 - (distance / 2)  # 假设距离在[0,2]范围内
            
            # 只保留超过阈值的结果
            if similarity >= threshold:
                processed_results.append({
                    'document': doc,
                    'metadata': metadata,
                    'similarity': similarity
                })
        
        # 按相似度排序并限制数量
        processed_results.sort(key=lambda x: x['similarity'], reverse=True)
        return processed_results[:k] 