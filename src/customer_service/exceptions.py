"""自定义异常层次"""


class KefuError(Exception):
    """所有业务异常的基类"""


class ConfigError(KefuError):
    """配置错误"""


class ModelLoadError(KefuError):
    """模型加载失败"""


class RetrievalError(KefuError):
    """检索失败"""


class GenerationError(KefuError):
    """回答生成失败"""


class DataError(KefuError):
    """数据访问失败"""
