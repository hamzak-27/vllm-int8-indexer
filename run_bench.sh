#!/usr/bin/env bash
# One-shot benchmark for a rented GPU box: env info -> tests -> benchmark -> print results.
# Usage: bash run_bench.sh
set -euo pipefail
cd "$(dirname "$0")"
nvidia-smi --query-gpu=name,compute_cap,memory.total,clocks.max.sm --format=csv
python -c "import torch, triton; print('torch', torch.__version__, 'triton', triton.__version__)" \
  || pip install -q torch triton
pip install -q pytest
python -m pytest -q 2>&1 | tail -3 | tee results_tests.txt
python bench.py | tee results_bench.txt
echo "===== copy everything below this line ====="
cat results_tests.txt results_bench.txt
cat results/bench_*A100*.json
