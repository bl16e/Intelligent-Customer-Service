import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import logging
import json

logger = logging.getLogger(__name__)

class QwenAnswerGenerator:
    """基于 Qwen2.5-4B 的回答生成器"""
    
    def __init__(self, model_name):
        """初始化生成器"""
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(
                model_name, 
                trust_remote_code=True
            )
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name,
                device_map="auto",
                trust_remote_code=True,
                torch_dtype=torch.float16,
                load_in_4bit=True
                # llm_int8_enable_fp32_cpu_offload=True
            ).eval()
            logger.info(f"Qwen 模型加载成功: {model_name}")
        except Exception as e:
            logger.error(f"加载 Qwen 模型失败: {str(e)}")
            raise
    
    def generate(self, context, query, max_length=512):
        """生成回答"""
        try:
            # 构建提示词
            prompt = self._build_prompt(query, context)
            
            # 生成回答
            response = self._generate_response(prompt, max_length)
            
            # 提取实际回答
            response = self._extract_response(response)
            
            # 清理和优化回答
            response = self._clean_response(response)
            
            return response
            
        except Exception as e:
            logger.error(f"生成回答失败: {str(e)}")
            return "抱歉，我现在无法生成回答。请稍后再试。"
    
    def _build_prompt(self, query, context):
        """构建提示词"""
        # 系统提示词
        system_prompt = (
            "你是一个专业的客服助手。请根据提供的信息回答用户问题。"
            "回答要简洁准确，只提供与问题直接相关的信息。"
            "不要在回答中包含系统提示词或参考信息。"
            "直接以对用户友好的方式回答问题。"
        )
        
        # 将上下文转换为字符串
        if isinstance(context, dict):
            context_str = ""
            if context.get("product_info"):
                context_str += f"产品信息：{context['product_info']}\n"
            if context.get("policy_info"):
                context_str += f"政策信息：{context['policy_info']}\n"
        else:
            context_str = str(context)
        
        return f"<system>{system_prompt}</system>\n<context>{context_str}</context>\n<user>{query}</user>\n<assistant>"
    
    def _generate_response(self, prompt, max_length):
        """使用 Qwen2.5 生成回答"""
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        
        with torch.no_grad():
            output_ids = self.model.generate(
                input_ids=inputs.input_ids,
                attention_mask=inputs.attention_mask,
                max_length=max_length,
                temperature=0.7,
                top_p=0.9,
                repetition_penalty=1.1,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id
            )
        
        response = self.tokenizer.decode(output_ids[0], skip_special_tokens=True)
        return response
    
    def _extract_response(self, response):
        """从生成的文本中提取实际回答"""
        # 移除提示词部分
        if "<assistant>" in response:
            response = response.split("<assistant>")[-1].strip()
        
        # 移除可能的系统相关文本
        response = response.replace("你是一个专业的客服助手。", "")
        response = response.replace("请根据提供的信息回答用户问题。", "")
        response = response.replace("回答要简洁准确，", "")
        response = response.replace("只提供与问题直接相关的信息。", "")
        
        return response.strip()
    
    def _clean_response(self, response):
        """清理和优化生成的回答"""
        # 移除多余的标点和空格
        response = response.strip("。.，, 　")
        
        # 确保回答的完整性
        if not response.endswith(("。", "!", "！", "?", "？")):
            response += "。"
        
        # 添加礼貌用语
        if not any(greeting in response for greeting in ["您好", "你好"]):
            response = f"您好！{response}"
        
        # 添加结束语
        if not any(closing in response for closing in ["如有", "欢迎", "随时"]):
            response = f"{response}如有其他问题，欢迎随时咨询。"
        
        return response
