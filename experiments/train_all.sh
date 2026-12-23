#!/bin/bash
# Train and validate on every usable interview, then build the final module. Needs the restricted data and a Slurm node with L4 GPUs.
# Usage: experiments/train_all.sh <data folder> <private folder> <server,server,...> [--compare]
# The servers are local Gemma addresses on the L4 node. The folds, written items and English vectors must exist: experiments/reproduce.sh makes them, then calls this script.
# --compare also repeats the classifiers that did not win: Gemma, and fine-tuned E5 and AfroXLMR (about 75 minutes on four T4 GPUs; set T4_NODE).
set -euo pipefail
D=$1; P=$2; S=$3; R=$D/release-deidentified; export PYTHONPATH=.
node() { srun -w dragon02 -n1 -c6 --mem=24G -t 60 "$@"; }
gpu() { node --gres=gpu:l4:1 "$P/mlenv/bin/python" "$@"; }

mkdir -p "$P/full/planner" "$P/full/router" "$P/full/amharic"; chmod 700 "$P/full"
python experiments/build_all.py "$R" "$P"
gpu experiments/embed_all.py "$P"
gpu experiments/train_planner_all.py embed "$P"
gpu experiments/amharic_all.py "$R" "$P" embed
node python experiments/annotate_all.py "$P" questions "$S" 12
node python experiments/train_planner_all.py label-rest "$P" "$S" 12

if [ "${4:-}" = --compare ]; then node python experiments/train_planner_all.py answered "$P" "$S" 12 || echo "Stopped early: the rows saved so far are used."; fi  # over an hour; one sensitivity check
python experiments/train_router_all.py "$P" docs/router_all_interviews.json
python experiments/train_planner_all.py "$P" docs/planner_all_interviews.json
python experiments/train_planner_all.py kept "$P" docs/planner_kept.json
python experiments/train_planner_all.py rows "$P"
python experiments/amharic_all.py "$R" "$P" cv
python experiments/amharic_all.py "$R" "$P" rows docs/amharic_kept.json

if [ "${4:-}" = --compare ]; then
  T() { srun -w "$T4_NODE" -n1 -c6 --mem=32G --gres=gpu:t4:1 -t 180 /usr/bin/env USE_HUB_KERNELS=0 HF_HUB_OFFLINE=1 "$P/mlenv/bin/python" experiments/finetune_router.py "$@"; }
  "$P/mlenv/bin/python" experiments/finetune_router.py prep "$P" "$R"; T frozen "$P"; T check "$P"
  for step in search final; do for i in 1 2 3 4; do T $step "$P" & done; wait; done
  python experiments/finetune_router.py score "$P" docs/finetune_router.json
  node python experiments/annotate_all.py "$P" types "$S" 12
  node python experiments/router_gemma.py "$P" ask zero "$S" 12; node python experiments/router_gemma.py "$P" ask written8 "$S" 12; node python experiments/router_gemma.py "$P" ask mixed "$S" 12
  node python experiments/amharic_all.py "$R" "$P" gemma "$S" 12; gpu experiments/amharic_all.py "$R" "$P" embed-translated
  python experiments/amharic_all.py "$R" "$P" counts; python experiments/amharic_all.py "$R" "$P" report docs/amharic_all_interviews.json
  python experiments/router_gemma.py "$P" fit; python experiments/router_gemma.py "$P" score docs/router_gemma.json
fi
gpu -m agridialogue_ai.build --release "$R" --private "$P"
echo "Built. Commit, then score the expert bench once: experiments/run_bench.sh $D $P $S"
