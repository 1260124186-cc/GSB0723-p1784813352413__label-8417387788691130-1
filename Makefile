# 计算光刻与版图优化仿真框架 - Makefile
#
# 常用命令:
#   make install      安装依赖（兼容版本范围）
#   make install-lock 安装精确锁定版本（用于复现）
#   make dev          开发模式运行（快速验证）
#   make experiment   实验模式运行（完整结果）
#   make benchmark    性能基准测试
#   make test         运行单元测试
#   make check        环境诊断
#   make info         显示环境信息
#   make docker-build 构建Docker镜像
#   make clean        清理生成文件

PYTHON ?= python3
BACKEND_DIR := backend
CLI := $(BACKEND_DIR)/cli.py
PYTHONPATH := $(BACKEND_DIR)

.PHONY: help install install-lock dev experiment benchmark test check info clean
.PHONY: docker-build docker-dev docker-experiment docker-benchmark docker-test docker-check docker-shell

help:
	@echo "计算光刻与版图优化仿真框架"
	@echo ""
	@echo "本地命令:"
	@echo "  make install        安装依赖（兼容版本范围）"
	@echo "  make install-lock   安装精确锁定版本（跨机器复现用）"
	@echo "  make dev            开发模式（快速验证，32x32，20次迭代）"
	@echo "  make experiment     实验模式（完整运行，64x64，100次迭代，固定种子）"
	@echo "  make benchmark      性能基准测试"
	@echo "  make test           运行单元测试"
	@echo "  make test-cov       运行测试并生成覆盖率"
	@echo "  make check          环境与配置诊断"
	@echo "  make info           显示系统环境信息"
	@echo "  make clean          清理缓存和结果文件"
	@echo ""
	@echo "Docker 命令:"
	@echo "  make docker-build   构建Docker镜像"
	@echo "  make docker-dev     Docker开发模式"
	@echo "  make docker-exp     Docker实验模式"
	@echo "  make docker-bench   Docker基准测试"
	@echo "  make docker-test    Docker运行测试"
	@echo "  make docker-check   Docker环境诊断"
	@echo "  make docker-shell   Docker交互式Shell"

install:
	cd $(BACKEND_DIR) && $(PYTHON) -m pip install -r requirements.txt

install-lock:
	cd $(BACKEND_DIR) && $(PYTHON) -m pip install -r requirements-lock.txt

dev:
	cd $(BACKEND_DIR) && PYTHONPATH=. $(PYTHON) cli.py run --mode dev

experiment:
	cd $(BACKEND_DIR) && PYTHONPATH=. $(PYTHON) cli.py run --mode experiment

benchmark:
	cd $(BACKEND_DIR) && PYTHONPATH=. $(PYTHON) cli.py benchmark

test:
	cd $(BACKEND_DIR) && PYTHONPATH=. $(PYTHON) -m pytest tests/ -v

test-cov:
	cd $(BACKEND_DIR) && PYTHONPATH=. $(PYTHON) -m pytest tests/ -v --cov=. --cov-report=term-missing

check:
	cd $(BACKEND_DIR) && PYTHONPATH=. $(PYTHON) cli.py check

info:
	cd $(BACKEND_DIR) && PYTHONPATH=. $(PYTHON) cli.py info

clean:
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name .pytest_cache -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name __numba_cache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete 2>/dev/null || true
	find . -type d -name .venv -exec rm -rf {} + 2>/dev/null || true
	@echo "已清理缓存文件"

docker-build:
	docker compose build

docker-dev:
	docker compose --profile dev up --build dev

docker-exp:
	docker compose up --build experiment

docker-bench:
	docker compose --profile benchmark up --build benchmark

docker-test:
	docker compose --profile test up --build test

docker-check:
	docker compose --profile check run --rm check

docker-shell:
	docker compose --profile shell run --rm shell
