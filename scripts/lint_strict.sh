#!/usr/bin/env bash
# Strict lint gate for the simplified modules only: ruff (lint/strict/ruff.toml) + basedpyright (all + no Any).
# Usage: scripts/lint_strict.sh <file.py>...
set -euo pipefail
cd "$(dirname "$0")/.."
[ "$#" -gt 0 ] || { echo "usage: $0 <file.py>..." >&2; exit 2; }
uv run -q --no-project --with ruff ruff check --config lint/strict/ruff.toml "$@"
uv run -q --no-project --with ruff ruff format --config lint/strict/ruff.toml --check "$@"
uv run -q --no-project --with basedpyright --with pytest basedpyright -p lint/strict/pyrightconfig.json "$@"
