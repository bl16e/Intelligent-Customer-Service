import os
import logging
import torch
import json

# 路径配置
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_DIR = os.path.join(BASE_DIR, "models")

# 确保必要的目录存在
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(os.path.join(MODEL_DIR, "intent_classifier"), exist_ok=True)

# 文件路径
QA_FILE = os.path.join(DATA_DIR, "qa.json")
PRODUCT_FILE = os.path.join(DATA_DIR, "products.json")
ORDER_FILE = os.path.join(DATA_DIR, "orders.json")

# 从JSON文件加载产品数据
def load_product_data():
    try:
        with open(PRODUCT_FILE, 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception as e:
        logger.error(f"加载产品数据失败: {str(e)}")
        return {"products": {}}

# 加载产品数据
PRODUCT_DB = load_product_data()

# 模型配置

QWEN_MODEL_NAME = "Qwen/Qwen1.5-4B"
RAG_MODEL_NAME = "Qwen/Qwen1.5-4B"  # RAG生成器使用的模型
USE_QWEN = True  # 是否使用Qwen模型
BERT_MODEL_NAME = "bert-base-chinese"
INTENT_MODEL_PATH = os.path.join(MODEL_DIR, "intent_classifier")

# 设备配置
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 训练配置
EPOCHS = 3
BATCH_SIZE = 16
LEARNING_RATE = 2e-5

# 日志配置
LOG_FORMAT = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
logging.basicConfig(level=logging.INFO, format=LOG_FORMAT)
logger = logging.getLogger(__name__)

# 意图标签
INTENT_LABELS = [
    "产品咨询",
    "价格咨询",
    "订单查询",
    "售后政策",
    "配送安装",
    "其他"
]

# 政策文档
POLICY_DOCS = {
    "退货政策": "商品自签收之日起7天内，如产品未使用、包装完整，可申请无理由退货。",
    "换货政策": "商品自签收之日起15天内，如产品质量问题，可申请换货。",
    "保修政策": "自签收之日起，手机类产品享受1年保修，家电类产品享受2年保修。",
    "配送政策": "全国范围内免费配送，偏远地区可能收取额外运费。普通地区48小时内发货，偏远地区72小时内发货。",
    "安装政策": "大件家电提供免费安装服务，需提前预约安装时间。安装师傅会在约定时间前与您联系确认。",
    "售后服务": "我们提供7*24小时售后服务支持。您可以通过在线客服、电话热线400-888-8888或邮件support@example.com联系我们。"
}

# 回复模板
RESPONSE_TEMPLATES = {
    'greeting': [
        "您好！我是智能客服助手，很高兴为您服务。请问有什么可以帮您？",
        "您好，欢迎咨询！请问需要了解什么问题？",
    ],
    'product_info': [
        "{product_name}的详细信息如下：\n价格：{price}元\n{specs}",
        "为您查询到{product_name}的信息：\n售价：{price}元\n{specs}"
    ],
    'policy_info': [
        "{policy_name}：{policy_content}",
        "关于{policy_name}，具体规定如下：\n{policy_content}"
    ],
    'thanks': [
        "不客气！如果还有其他问题，随时都可以询问我。",
        "很高兴能帮到您！还有什么我可以帮您的吗？",
    ],
    'unknown': [
        "抱歉，我可能没有完全理解您的问题。您能具体描述一下吗？",
        "对不起，我需要更多信息才能帮助您。请问您具体想了解什么？",
    ],
    'error': [
        "抱歉，系统处理您的请求时遇到了问题。请稍后再试或换个方式提问。",
        "非常抱歉，当前无法正确处理您的请求。请您稍后再试。",
    ]
} 