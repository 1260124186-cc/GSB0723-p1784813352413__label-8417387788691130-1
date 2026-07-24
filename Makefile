# 计算光刻仿真框架 —— 常用入口收敛
# ---------------------------------------------------------------
# 本地与 Docker 两套场景的常见命令都收敛到这里，两台机器照抄即可。
# 所有目标都不改动 core/ 与 algorithms/ 的算法实现。
#
#   make help          查看全部命令
# ---------------------------------------------------------------

.DEFAULT_GOAL := help
BACKEND := backend
PY := PYTHONPATH=$(BACKEND) python -m

.PHONY: help install install-dev doctor dev experiment benchmark test cov \
        docker-build docker-dev docker-experiment docker-benchmark docker-test docker-doctor clean

help: ## 显示所有可用命令
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) \
		| awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-20s\033[0m %s\n", $$1, $$2}'

## ---------- 本地场景 ----------

install: ## 安装锁定版本依赖（用于复现实验）
	pip install -r $(BACKEND)/requirements.lock

install-dev: ## 安装声明式范围依赖（用于日常开发）
	pip install -r $(BACKEND)/requirements.txt

doctor: ## 运行前体检：环境/配置/数据/运行时 分层排障
	cd $(BACKEND) && python -m cli doctor --manifest

dev: ## 日常开发：快跑，体检为软告警
	cd $(BACKEND) && python -m cli dev

experiment: ## 批量实验：按配置批量跑 + 强制体检 + 固定种子 + 分目录落盘
	cd $(BACKEND) && python -m cli experiment --config config/experiment_example.yaml --seed 42

benchmark: ## 性能基准测试（多次重复计时）
	cd $(BACKEND) && python -m cli benchmark --config config/experiment_example.yaml --repeat 5

test: ## 运行单元测试
	cd $(BACKEND) && python -m cli test

cov: ## 运行单元测试并输出覆盖率
	cd $(BACKEND) && python -m cli test --cov

compare: ## 比对两份运行清单：make compare LEFT=... RIGHT=...
	cd $(BACKEND) && python -m cli compare $(LEFT) $(RIGHT)

## ---------- Docker 场景 ----------

docker-build: ## 构建镜像（使用锁定依赖）
	docker compose build

docker-dev: ## Docker 日常开发
	docker compose up dev

docker-experiment: ## Docker 批量实验
	docker compose --profile experiment up experiment

docker-benchmark: ## Docker 性能基准
	docker compose --profile benchmark up benchmark

docker-test: ## Docker 单元测试
	docker compose --profile test up test

docker-doctor: ## Docker 运行前体检
	docker compose --profile doctor run --rm doctor

clean: ## 清理缓存与临时产物（保留 results/）
	find . -type d -name __pycache__ -prune -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name .pytest_cache -prune -exec rm -rf {} + 2>/dev/null || true
	rm -rf $(BACKEND)/.coverage htmlcov 2>/dev/null || true
