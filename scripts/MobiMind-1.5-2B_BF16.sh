#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
exec .venv-vllm/bin/python -m benchmark.cli serve mobibf2
