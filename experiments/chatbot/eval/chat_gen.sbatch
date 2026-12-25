#!/bin/bash
#SBATCH -J tl-chat-test --gres=gpu:l4:1 -c 4 --mem=40G -t 2:00:00 --array=0-5
#SBATCH -o logs/%x_%a_%A.log
# tasks 0-2: the untrained 9B, 3-5: the trained one
umask 077; D=$AGRI_PRIVATE/textllm; export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false USE_HUB_KERNELS=NO OMP_NUM_THREADS=2; I=$SLURM_ARRAY_TASK_ID
if [ $I -lt 3 ]; then W=base; O=base; else W=$D/chat/runs/l4/best; O=tuned; fi
exec ${AGRI_PYTHON:-python} -I $D/eval/chat_gen.py $W $D/eval/chat_test/$O $((I % 3)) 3
