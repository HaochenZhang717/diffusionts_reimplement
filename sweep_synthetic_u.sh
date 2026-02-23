#!/bin/bash

# ==============================
# GPU
# ==============================
export CUDA_VISIBLE_DEVICES=3

# ==============================
# 固定模型参数
# ==============================
SEQ_LEN=128
FEATURE_SIZE=1
N_LAYER_ENC=4
N_LAYER_DEC=4
D_MODEL=96
N_HEADS=4
EPOCHS=1400
EMA_DECAY=0.995

# ==============================
# Sweep 参数
# ==============================
LR_LIST=(5e-4 1e-4 5e-5)
BATCH_LIST=(128 256 512)

# ==============================
# 日志目录
# ==============================
LOG_DIR=logs
mkdir -p $LOG_DIR

# ==============================
# Sweep 循环
# ==============================
for LR in "${LR_LIST[@]}"
do
  for BATCH_SIZE in "${BATCH_LIST[@]}"
  do

    TIME=$(date +"%Y%m%d_%H%M%S")

    CKPT_DIR="../ckpts_diffusionts/bs${BATCH_SIZE}_lr${LR}"

    echo "==============================================="
    echo "Running LR=$LR | BS=$BATCH_SIZE"
    echo "==============================================="

    python train.py \
        --seq_len $SEQ_LEN \
        --feature_size $FEATURE_SIZE \
        --n_layer_enc $N_LAYER_ENC \
        --n_layer_dec $N_LAYER_DEC \
        --d_model $D_MODEL \
        --n_heads $N_HEADS \
        --batch_size $BATCH_SIZE \
        --lr $LR \
        --epochs $EPOCHS \
        --ckpt_dir $CKPT_DIR \
        --ema_decay $EMA_DECAY

  done
done