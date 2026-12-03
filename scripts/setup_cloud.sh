#!/usr/bin/env bash
# Fresh Colab / Kaggle Linux GPU env. Do not mix with the Windows myVenv torch.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

python -m pip install -U pip
python -m pip install -e ".[dev]"
# vLLM pins its own torch; install in this env only, never into myVenv.
python -m pip install "vllm" || echo "WARN: vllm install failed; continue with probe only"

echo "=== nvidia-smi ==="
nvidia-smi || true

echo "=== jpri probe ==="
PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}" python -m metering.probe
