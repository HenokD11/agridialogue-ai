#!/bin/bash
#SBATCH -J tl-chat-ft --gres=gpu:l4:1 -c 4 --mem=60G -t 2-00:00:00 --requeue --open-mode=append
#SBATCH -o logs/%x_%j.log
# Chat training on the L4s: sbatch --gres=gpu:l4:N train_chat.sbatch --data ... --out ...  (arguments go to train_chat.py)
umask 077; PY=${AGRI_PYTHON:-python}; D=$AGRI_PRIVATE/textllm
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false USE_HUB_KERNELS=NO OMP_NUM_THREADS=2 PYTORCH_ALLOC_CONF=expandable_segments:True
nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader -l 30 >> $D/logs/gpu_${SLURM_JOB_ID}.csv & N=$!
$PY -I -m torch.distributed.run --standalone --nproc_per_node=$SLURM_GPUS_ON_NODE $D/train/train_chat.py "$@"; R=$?
kill $N; exit $R
