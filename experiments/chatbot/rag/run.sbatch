#!/bin/bash
#SBATCH --gres=gpu:l4:1 -c 4 --mem=40G -t 2:00:00 -o logs/%x_%j.log
umask 077; export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false USE_HUB_KERNELS=NO OMP_NUM_THREADS=4
exec ${AGRI_PYTHON:-python} -I $AGRI_PRIVATE/textllm/rag/"$@"
