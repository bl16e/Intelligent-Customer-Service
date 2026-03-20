# 智能客服系统

> 基于 RAG + 意图识别 + LLM 的中文智能客服，支持产品咨询、订单查询、售后政策等场景。

## 技术栈

| 组件 | 技术 |
|------|------|
| 意图识别 | BERT（bert-base-chinese）微调 |
| 向量检索 | sentence-transformers + cosine similarity |
| 稀疏检索 | BM25（rank-bm25）|
| LLM 生成 | Qwen1.5-4B（4-bit 量化）|
| Web 框架 | Flask 3.x + Pydantic v2 |
| 配置管理 | pydantic-settings |

## 快速开始

### 1. 安装依赖

```bash
pip install -e ".[dev]"
# 或
pip install -r requirements.txt
```

### 2. 配置环境变量

```bash
cp .env.example .env
# 按需修改 .env 中的模型路径等参数
```

### 3. 训练意图分类器

```bash
python scripts/train_classifier.py
```

### 4. 启动服务

```bash
python -m customer_service
```

### 5. Docker 启动

```bash
docker compose up --build
```

## API

### POST /chat

```json
// 请求
{"user_id": "U001", "query": "这个手机多少钱？"}

// 响应
{"status": "success", "answer": "...", "timestamp": "..."}
```

### GET /status

返回当前服务状态与运行模式。

### POST /set_mode

```json
{"mode": "hybrid"}  // base | rag | hybrid
```

## 测试

```bash
# 单元测试（无需 GPU）
pytest tests/unit/ -v

# 集成测试（无需 GPU）
pytest tests/integration/ -v

# 全量
pytest -v --cov=src/customer_service
```

## 项目结构

```
customer_service/
├── src/
│   ├── config.py          # pydantic-settings 配置
│   ├── exceptions.py      # 自定义异常层次
│   ├── app.py             # Flask 应用工厂
│   ├── api/               # HTTP 层（routes + schemas）
│   ├── core/              # 业务逻辑（分类器 / 生成器 / 对话管理）
│   ├── retrieval/         # RAG 检索层（向量 / BM25 / 重排序）
│   └── data/              # 数据访问层（产品 / 订单）
├── data/                  # JSON 数据文件
├── scripts/               # 训练 & CLI 工具
├── tests/                 # 单元 + 集成测试
├── Dockerfile
├── docker-compose.yml
└── pyproject.toml
```

## 已修复的 Bug

| Bug | 位置 | 说明 |
|-----|------|------|
| B1 | dialog_manager | `EnhancedRetriever` 不存在，改为 `VectorRetriever` |
| B2 | dialog_manager | 硬编码模型路径，改用 `settings.qwen_model_name` |
| B3 | dialog_manager | `order_data` 未初始化，改用 `OrderRepository` |
| B4 | answer_generator | `generate()` 签名错误，添加 `history` 参数 |
| B5 | config | `logger` 在定义前使用，重构为 `pydantic-settings` |
| B6 | requirements | 缺少 `rank-bm25`、`chromadb`、`jieba`；移除无效 `logging==0.4.9.6` | 