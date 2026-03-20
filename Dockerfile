# ── 阶段一：构建依赖 ─────────────────────────────────────────────────────────
FROM python:3.11-slim AS builder

WORKDIR /build

COPY requirements.txt .
RUN pip install --no-cache-dir --prefix=/install -r requirements.txt


# ── 阶段二：运行时镜像 ────────────────────────────────────────────────────────
FROM python:3.11-slim

WORKDIR /app

# 从 builder 复制已安装的包
COPY --from=builder /install /usr/local

# 复制项目代码和数据
COPY src/ src/
COPY data/ data/
COPY logging.conf .
COPY pyproject.toml .

# 安装本项目（可编辑模式无法用于生产，改用正式安装）
RUN pip install --no-cache-dir -e .

# 运行时目录
RUN mkdir -p logs model_weights/intent_classifier

EXPOSE 5000

ENV PYTHONUNBUFFERED=1

CMD ["python", "-m", "customer_service"]
