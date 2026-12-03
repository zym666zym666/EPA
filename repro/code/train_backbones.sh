#!/bin/bash
# Usage: bash train_backbones.sh <shard 0|1> [split] [part]
set -u
CF=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$CF"
SHARD=${1:-0}
SPLIT=${2:-1}
PART=${3:-0}
PY=${PYTHON:-$( [ -x "$CF/venv/bin/python" ] && echo "$CF/venv/bin/python" || echo python3 )}
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=${GPU:-$SHARD}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
LOGD=$CF/repro/logs
mkdir -p "$LOGD"

MODELS=(PatchTST FreTS MICN)
DATASETS=(ETTh1 ETTh2 ETTm1 ETTm2 exchange_rate weather)
HORIZONS=(96 192 336 720)
SEEDS=(0 1 2)

i=0
j=0
for MD in "${MODELS[@]}"; do
 for S in "${SEEDS[@]}"; do
  for DS in "${DATASETS[@]}"; do
    for H in "${HORIZONS[@]}"; do
      if [ $((i % 2)) -ne $SHARD ]; then i=$((i+1)); continue; fi
      i=$((i+1))
      if [ $((j % SPLIT)) -ne $PART ]; then j=$((j+1)); continue; fi
      j=$((j+1))
      CKPT=./checkpoints/${MD}/${DS}_${H}/seed${S}
      [ -f "${CKPT}/checkpoint_best.pth" ] && continue
      echo "[tb-w${SHARD}] TRAIN ${MD} seed=$S ds=$DS h=$H"
      $PY main.py \
        DATA.BASE_DIR ./data/ DATA.NAME ${DS} DATA.PRED_LEN ${H} \
        MODEL.NAME ${MD} MODEL.pred_len ${H} \
        SEED ${S} \
        TRAIN.ENABLE True TRAIN.CHECKPOINT_DIR ${CKPT} \
        > ${LOGD}/train_${MD}_${DS}_${H}_s${S}.log 2>&1 \
      && echo "[tb-w${SHARD}] OK ${MD} ${DS}_${H} s${S}" \
      || echo "[tb-w${SHARD}] FAIL ${MD} ${DS}_${H} s${S} (see log)"
    done
  done
 done
done
echo "[tb-w${SHARD}] ALL TRAINING FINISHED"
