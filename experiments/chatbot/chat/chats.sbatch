#!/bin/bash
#SBATCH --gres=gpu:t4:2 -c 4 --mem=40G -t 1-00:00:00
#SBATCH -o logs/%x_%j.log
# chats.sbatch GGUF OUTNAME [make_chats.py options]
umask 077; A=$AGRI_PRIVATE; L=$A/llama/cu128; export LD_LIBRARY_PATH=$L/bin/llama-b13656:$L/rt/cudart-llama-b13656-bin-ubuntu-cuda-12.8-x64
G=$1; O=$2; shift 2; PORT=$((20000 + SLURM_JOB_ID % 20000)); T=$A/textllm
$L/bin/llama-b13656/llama-server -m $A/models/$G -ngl 99 -np ${NP:-8} -kvu -c ${CTX:-24576} -ub 256 --cache-ram 0 --host 127.0.0.1 --port $PORT --jinja --offline --no-webui --log-disable > /dev/null 2> $T/logs/llama_$SLURM_JOB_ID.err & SRV=$!
until curl -sf http://127.0.0.1:$PORT/health > /dev/null; do kill -0 $SRV || { echo "server failed to start"; exit 1; }; sleep 3; done; echo "server up"
${AGRI_PYTHON:-python} -I $T/chat/make_chats.py http://127.0.0.1:$PORT $T/chat/$O --workers ${NP:-8} "$@"; R=$?
kill $SRV; wait $SRV; exit $R
