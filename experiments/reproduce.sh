#!/bin/bash
# Regenerate the reported numbers with the current version. Needs the restricted data, the private folder with folds and models, and a Slurm node with L4 GPUs.
# Usage: experiments/reproduce.sh <data folder> <private folder>
set -euo pipefail
D=$1; P=$2; R=$D/release-deidentified; export PYTHONPATH=.
gpu() { srun -w dragon02 -n1 -c6 --mem=24G --gres=gpu:l4:1 -t 20 "$P/mlenv/bin/python" "$@"; }
job=$(sbatch --parsable "$P/serve_many.sh"); trap 'scancel $job' EXIT
servers=$(echo http://127.0.0.1:809{1..5} | tr ' ' ,)

python data_pipeline/audit.py --data "$D" --private "$P" --out docs/data_audit.json
python -m agridialogue_ai.evaluate --release "$R" --bench "$D/hf-bench-upload" --out "$P/results_0.1.0.json"
python experiments/build_sets.py --data "$D" --private "$P"
gpu experiments/embed_sets.py "$P" multilingual-e5-large-instruct & gpu experiments/embed_sets.py "$P" AfriE5-Large-instruct & wait
gpu experiments/embed_before.py "$P"
for part in router planner search; do python experiments/compare.py "$part" "$P" & done; wait
python experiments/amharic_and_match.py "$P"

for i in 1 2 3 4 5; do until grep -q listening "$P/server_$i.log"; do sleep 3; done; done
[ -e "$P/full/planner/training_rows.npz" ] && [ -e "$P/full/amharic/training_rows.npz" ] || experiments/train_all.sh "$D" "$P" "$servers"
gpu experiments/blind_safety.py "$P/blind_safety.json"
gpu experiments/blind_safety.py "$P/blind_safety.json" --model
gpu experiments/safety_end_to_end.py "$R" "$P" "$P/blind_safety_2.json" "$P/safety_e2e_2.json" "$servers"
gpu experiments/draft_test.py "$P"
experiments/run_bench.sh "$D" "$P" "$servers"
