#!/bin/bash
# Score the bench on committed code. Usage: experiments/run_bench.sh <data folder> <private folder> <server,server,...>
set -euo pipefail
[ -z "$(git status --porcelain)" ] || { echo "Commit the code first."; exit 1; }
code=$(git rev-parse HEAD); mkdir -p "$2/bench"
[ ! -e "$2/bench/$code.json" ] || { echo "This version has already been scored: $2/bench/$code.json"; exit 1; }
export PYTHONPATH=.
srun -w dragon02 -n1 -c6 --mem=24G --gres=gpu:l4:1 -t 20 "$2/mlenv/bin/python" -m agridialogue_ai.bench --code "$code" \
  --release "$1/release-deidentified" --bench "$1/hf-bench-upload" --private "$2" --out "$2/bench/$code.json" --servers "$3"
