"""自定义异常层次"""


class customer_serviceError(Exception):
    """所有业务异常的基类"""


class ConfigError(customer_serviceError):
    """配置错误"""


class ModelLoadError(customer_serviceError):
    """模型加载失败"""


class RetrievalError(customer_serviceError):
    """检索失败"""


class GenerationError(customer_serviceError):
    """回答生成失败"""


class DataError(customer_serviceError):
    """数据访问失败"""
