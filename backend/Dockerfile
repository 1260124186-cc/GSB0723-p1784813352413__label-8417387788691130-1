# 计算光刻仿真框架 Dockerfile
# 支持 ARM64 和 AMD64 架构
# 目标：可复现的实验环境，固定 Python 版本和系统依赖
# Python 版本锁定 3.11.8，与 .python-version 一致

FROM python:3.11.8-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    MPLBACKEND=Agg \
    NUMBA_CACHE_DIR=/tmp/numba_cache \
    PYTHONPATH=/app

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

RUN mkdir -p /app/results /app/.numba_cache

RUN useradd -m -u 1000 litho && chown -R litho:litho /app
USER litho

CMD ["python", "-m", "cli", "dev"]
