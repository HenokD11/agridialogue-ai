#!/bin/bash
#SBATCH --gres=gpu:l4:1 -c 4 --mem=40G -t 10:00:00 -o logs/%x_%j.log
umask 077; D=$AGRI_PRIVATE/textllm; export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false USE_HUB_KERNELS=NO OMP_NUM_THREADS=4
rm -f $D/demo/address; export BIND=${BIND:-127.0.0.1}; exec ${AGRI_PYTHON:-python} -I $D/demo/model.py
