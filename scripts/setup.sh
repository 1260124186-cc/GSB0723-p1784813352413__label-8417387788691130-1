#!/usr/bin/env bash
# 环境初始化脚本：固定 Python 版本 + 创建虚拟环境 + 安装依赖
# 用法: bash scripts/setup.sh
# 换机后第一步运行此脚本，确保本地 Python 版本与 Docker 基础镜像一致。
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
BACKEND_DIR="$PROJECT_ROOT/backend"
VENV_DIR="$PROJECT_ROOT/.venv"

REQUIRED_PYTHON="3.11.8"
REQUIRED_MAJOR_MINOR="3.11"

echo "============================================"
echo "计算光刻仿真框架 - 环境初始化"
echo "要求 Python: $REQUIRED_PYTHON"
echo "============================================"

# 1. 查找符合版本要求的 Python 解释器
find_python() {
    local py=""

    if command -v pyenv &>/dev/null; then
        local pyenv_ver
        pyenv_ver=$(pyenv versions --bare 2>/dev/null | grep "^${REQUIRED_MAJOR_MINOR}" | sort -V | tail -1 || true)
        if [ -n "$pyenv_ver" ]; then
            py=$(pyenv prefix "$pyenv_ver" 2>/dev/null)/bin/python
        fi
    fi

    if [ -z "$py" ] || [ ! -x "$py" ]; then
        for cand in python3.11 python3.10 python3; do
            if command -v "$cand" &>/dev/null; then
                local ver
                ver=$("$cand" -c 'import sys; print("%d.%d.%d" % sys.version_info[:3])' 2>/dev/null || echo "0.0.0")
                if [ "${ver%.*}" = "$REQUIRED_MAJOR_MINOR" ]; then
                    py=$(command -v "$cand")
                    break
                fi
            fi
        done
    fi

    echo "$py"
}

PYTHON_BIN=$(find_python)

if [ -z "$PYTHON_BIN" ] || [ ! -x "$PYTHON_BIN" ]; then
    echo ""
    echo "[错误] 未找到 Python $REQUIRED_MAJOR_MINOR.x。"
    echo ""
    echo "安装方式（任选其一）："
    echo "  1. pyenv:   pyenv install $REQUIRED_PYTHON"
    echo "  2. Homebrew: brew install python@3.11"
    echo "  3. 官网下载: https://www.python.org/downloads/release/python-3118/"
    echo ""
    echo "安装后重新运行: bash scripts/setup.sh"
    exit 1
fi

PYTHON_VER=$("$PYTHON_BIN" -c 'import sys; print("%d.%d.%d" % sys.version_info[:3])')
echo "找到 Python: $PYTHON_BIN ($PYTHON_VER)"

# 2. 创建虚拟环境
if [ ! -d "$VENV_DIR" ]; then
    echo "创建虚拟环境: $VENV_DIR"
    "$PYTHON_BIN" -m venv "$VENV_DIR"
else
    echo "虚拟环境已存在: $VENV_DIR"
fi

# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate"

VENV_PY_VER=$(python -c 'import sys; print("%d.%d.%d" % sys.version_info[:3])')
echo "虚拟环境 Python: $(which python) ($VENV_PY_VER)"

# 3. 升级 pip 并安装依赖
echo "安装依赖..."
pip install --upgrade pip setuptools wheel
pip install -r "$BACKEND_DIR/requirements.txt"

echo ""
echo "============================================"
echo "环境初始化完成！"
echo ""
echo "使用方式："
echo "  source $VENV_DIR/bin/activate"
echo "  cd backend && python -m cli dev"
echo ""
echo "或者直接使用 Makefile（自动使用 .venv）："
echo "  make dev"
echo "  make experiment"
echo "  make benchmark"
echo "  make doctor"
echo "============================================"
