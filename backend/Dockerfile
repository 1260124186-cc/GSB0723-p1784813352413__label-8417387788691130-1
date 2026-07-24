# 计算光刻仿真框架 Dockerfile
# 支持 ARM64 和 AMD64 架构
# 构建：docker build -t litho-sim .

FROM python:3.11-slim

LABEL maintainer="Lithography Simulation Team"
LABEL description="Computational Lithography Mask Optimization Framework"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/app \
    NUMBA_CACHE_DIR=/tmp/numba_cache \
    MPLBACKEND=Agg \
    LITHO_MODE=experiment

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements-lock.txt .
RUN pip install --no-cache-dir -r requirements-lock.txt

COPY . .

RUN chmod +x docker-entrypoint.sh && \
    mkdir -p /app/results /tmp/numba_cache

RUN python3 -c "from utils.env_check import check_python_version, check_packages, check_numba_jit; check_python_version(); print('Environment pre-check passed')"

ENTRYPOINT ["./docker-entrypoint.sh"]
CMD ["experiment"]
