#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$PROJECT_ROOT/backend"

export PYTHONPATH="${PROJECT_ROOT}/backend:${PYTHONPATH:-}"
export MPLBACKEND="${MPLBACKEND:-Agg}"
export NUMBA_CACHE_DIR="${NUMBA_CACHE_DIR:-/tmp/numba_cache}"

exec python3 -m cli experiment "$@"
