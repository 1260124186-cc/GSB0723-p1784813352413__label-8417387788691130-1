#!/bin/bash
# 计算光刻仿真框架 - Docker 入口脚本
#
# 设计原则：本地和 Docker 使用同一套 CLI 参数，entrypoint 仅做两件事：
#   1. 设置必要环境变量
#   2. 将参数透传给 python3 cli.py
#
# 用法（与本地 CLI 完全一致）：
#   docker compose up experiment                          # 默认命令
#   docker compose run --rm dev                           # 开发模式快捷方式
#   docker compose run --rm check -- --config my.yaml     # 诊断指定配置
#   docker compose run --rm experiment -- run --mode dev --seed 99  # 透传任意参数
#   docker compose run --rm shell                         # 交互式Shell

set -e

export PYTHONUNBUFFERED=1
export PYTHONPATH=/app
export NUMBA_CACHE_DIR=/tmp/numba_cache
export MPLBACKEND=Agg

mkdir -p /app/results /tmp/numba_cache

if [ $# -eq 0 ]; then
    MODE="${LITHO_MODE:-experiment}"
    echo "============================================================"
    echo "  计算光刻与版图优化仿真框架"
    echo "  模式: ${MODE} (LITHO_MODE)"
    echo "  Python: $(python3 --version 2>&1)"
    echo "  时间: $(date -Iseconds)"
    echo "============================================================"
    echo ""
    case "$MODE" in
        dev)        exec python3 cli.py run --mode dev --no-check ;;
        experiment) exec python3 cli.py run --mode experiment ;;
        benchmark)  exec python3 cli.py benchmark ;;
        test)       exec python3 cli.py test --verbose ;;
        check)      exec python3 cli.py check ;;
        info)       exec python3 cli.py info ;;
        shell)      exec /bin/bash ;;
        *)          echo "未知 LITHO_MODE: $MODE"; exec python3 cli.py "$MODE" ;;
    esac
fi

case "$1" in
    dev)
        shift
        echo "[dev] 开发模式"
        exec python3 cli.py run --mode dev --no-check "$@"
        ;;
    experiment)
        shift
        echo "[experiment] 实验模式"
        exec python3 cli.py run --mode experiment "$@"
        ;;
    benchmark)
        shift
        echo "[benchmark] 基准测试"
        exec python3 cli.py benchmark "$@"
        ;;
    test)
        shift
        echo "[test] 单元测试"
        exec python3 cli.py test "$@"
        ;;
    check)
        shift
        echo "[check] 环境诊断"
        exec python3 cli.py check "$@"
        ;;
    info)
        shift
        exec python3 cli.py info "$@"
        ;;
    shell)
        echo "[shell] 交互式Shell"
        exec /bin/bash
        ;;
    *)
        exec python3 cli.py "$@"
        ;;
esac
