#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$PROJECT_ROOT/backend"

export PYTHONPATH="${PROJECT_ROOT}/backend:${PYTHONPATH:-}"

exec python3 -m cli doctor "$@"
