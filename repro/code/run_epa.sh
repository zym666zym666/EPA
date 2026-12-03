#!/bin/bash
# Full EPA reproduction: 5 backbones x 6 datasets x 4 horizons x 3 seeds = 360 cells
# Prerequisite: frozen checkpoints of the 5 backbones under checkpoints/ (see train_backbones.sh)
# Usage: bash repro/code/run_epa.sh [parallel jobs, default 4]
set -u
cd "$(dirname "$0")/../.."
PY=${PYTHON:-$( [ -x venv/bin/python ] && echo venv/bin/python || echo python3 )}
JOBS=${1:-4}
for M in DLinear FreTS iTransformer MICN PatchTST; do
  for DS in ETTh1 ETTh2 ETTm1 ETTm2 exchange_rate weather; do
    for H in 96 192 336 720; do
      for S in 0 1 2; do
        echo "$M $DS $H $S"
      done
    done
  done
done | xargs -P "$JOBS" -n 4 bash -c '
  M=$0; DS=$1; H=$2; S=$3
  # low-rank basis: K=64 by default, K=32 at H=720
  K=$([ "$H" = 720 ] && echo 32 || echo 64)
  OUT=./results/EPA/${M}/${DS}_${H}/seed${S}
  [ -f "${OUT}/test_mse.npy" ] && exit 0
  nice -n 19 env OMP_NUM_THREADS=3 timeout 3600 '"$PY"' main.py \
    DATA.BASE_DIR ./data/ DATA.NAME ${DS} DATA.PRED_LEN ${H} \
    MODEL.NAME ${M} MODEL.pred_len ${H} SEED ${S} TRAIN.ENABLE False \
    TRAIN.CHECKPOINT_DIR ./checkpoints/${M}/${DS}_${H}/seed${S} \
    TTA.ENABLE True TEST.ENABLE False TTA.EPA.RANK_K ${K} RESULT_DIR ./results/EPA/
'
echo "EPA-DONE: $(find results/EPA -name test_mse.npy | wc -l)/360"
