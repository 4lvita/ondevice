#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
exec .venv-vllm/bin/python -c 'from benchmark.mobimind import serve; serve()'
