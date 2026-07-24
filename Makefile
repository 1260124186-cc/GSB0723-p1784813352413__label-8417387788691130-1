# 计算光刻仿真框架 Makefile
# 本地开发统一使用 .venv 中的 Python（由 scripts/setup.sh 创建）
# 如需绕过 venv：make dev PYTHON=python3

VENV_DIR := .venv
VENV_PYTHON := $(VENV_DIR)/bin/python
BACKEND_DIR := backend
DOCKER_COMPOSE := docker compose

# 如果 venv 存在则使用它，否则使用系统 python3
ifeq ($(wildcard $(VENV_PYTHON)),)
PYTHON ?= python3
else
PYTHON := $(VENV_PYTHON)
endif

CLI := cd $(BACKEND_DIR) && PYTHONPATH=. $(PYTHON) -m cli

.PHONY: help setup install dev experiment benchmark doctor test clean \
        docker-build docker-dev docker-experiment docker-benchmark \
        docker-doctor docker-test docker-down

help:
	@echo "计算光刻仿真框架 - 可用命令："
	@echo ""
	@echo "  环境初始化："
	@echo "    make setup        创建 .venv 并安装依赖（换机后第一步）"
	@echo "    make install      仅安装/更新依赖"
	@echo ""
	@echo "  本地运行（使用 .venv）："
	@echo "    make doctor       环境自检"
	@echo "    make dev          开发模式（小图、少迭代）"
	@echo "    make experiment   批量实验模式（固定种子、可复现）"
	@echo "    make benchmark    性能基准测试"
	@echo "    make test         单元测试"
	@echo ""
	@echo "  Docker 运行："
	@echo "    make docker-build      构建镜像"
	@echo "    make docker-dev        Docker 开发模式"
	@echo "    make docker-experiment Docker 实验模式"
	@echo "    make docker-benchmark  Docker benchmark"
	@echo "    make docker-doctor     Docker 环境自检"
	@echo "    make docker-test       Docker 测试"
	@echo "    make docker-down       停止容器"
	@echo ""
	@echo "  其他："
	@echo "    make clean        清理缓存和结果"

setup:
	bash scripts/setup.sh

install:
	cd $(BACKEND_DIR) && $(PYTHON) -m pip install -r requirements.txt

doctor:
	$(CLI) doctor

dev:
	$(CLI) dev

experiment:
	$(CLI) experiment

benchmark:
	$(CLI) benchmark

test:
	$(CLI) test

clean:
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name .pytest_cache -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name htmlcov -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name '*.pyc' -delete 2>/dev/null || true
	rm -rf $(BACKEND_DIR)/results/* 2>/dev/null || true
	rm -rf results/* 2>/dev/null || true

docker-build:
	$(DOCKER_COMPOSE) build

docker-dev:
	$(DOCKER_COMPOSE) --profile dev run --rm dev

docker-experiment:
	$(DOCKER_COMPOSE) --profile experiment run --rm experiment

docker-benchmark:
	$(DOCKER_COMPOSE) --profile benchmark run --rm benchmark

docker-doctor:
	$(DOCKER_COMPOSE) --profile dev run --rm doctor

docker-test:
	$(DOCKER_COMPOSE) --profile test run --rm test

docker-down:
	$(DOCKER_COMPOSE) down --remove-orphans
