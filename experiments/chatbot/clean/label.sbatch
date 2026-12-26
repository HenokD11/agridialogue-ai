#!/bin/bash
#SBATCH --gres=gpu:t4:2 -c 4 --mem=40G -t 1-00:00:00
#SBATCH -o logs/%x_%j.log
# SHARD=0 SHARDS=1 sbatch label.sbatch GGUF   (GGUF: model file under $AGRI_PRIVATE/models)
umask 077; A=$AGRI_PRIVATE; L=$A/llama/cu128; export LD_LIBRARY_PATH=$L/bin/llama-b13656:$L/rt/cudart-llama-b13656-bin-ubuntu-cuda-12.8-x64
G=$1; PORT=$((20000 + SLURM_JOB_ID % 20000)); T=$A/textllm
$L/bin/llama-b13656/llama-server -m $A/models/$G -ngl 99 -np ${NP:-8} -kvu -c ${CTX:-24576} -ub 256 --cache-ram 0 --host 127.0.0.1 --port $PORT --jinja --offline --no-webui --log-disable > /dev/null 2> $T/logs/llama_$SLURM_JOB_ID.err & SRV=$!
until curl -sf http://127.0.0.1:$PORT/health > /dev/null; do kill -0 $SRV || { echo "server failed to start"; exit 1; }; sleep 3; done; echo "server up"
X=${AGRI_PYTHON:-python}; $X -I $T/clean/label.py http://127.0.0.1:$PORT $SHARD $SHARDS; R=$?
kill $SRV; wait $SRV; exit $R
