#!/bin/bash
# Baseline grid over all backbones: MODEL x METHODS x 6 datasets x HORIZONS x 3 seeds (idempotent, .done marker)
# Dispatches one process per run and gates concurrency on free GPU memory.
# Usage: bash run_baselines.sh [MODEL] [PAR] [METHODS] [HORIZONS]
#   METHODS   defaults to all; pass e.g. "ADAPT_Z" to run a single method
set -u
CF=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$CF"
MODEL=${1:-FreTS}
PAR=${2:-6}
SEL_M=${3:-"COSA_F COSA_P TAFAS PETSA ADAPT_Z"}
SEL_H=${4:-"96 192 336 720"}
PY=${PYTHON:-$( [ -x "$CF/venv/bin/python" ] && echo "$CF/venv/bin/python" || echo python3 )}
LOGD=$CF/repro/logs
CSV=$CF/repro/results/results_bl_${MODEL}.csv
mkdir -p "$LOGD"

GPU_ID=${GPU_ID:-0}
RES_FILE=${RES_FILE:-/tmp/gpu_reserve.txt}

gpu_mem() {  # $1=used|free
  nvidia-smi --query-gpu=memory.$1 --format=csv,noheader,nounits -i "$GPU_ID" \
    | head -1 | tr -d ' '
}

need_mb() {  #  × （ + ）
  local base
  case $1 in
    96|192) base=2600;;
    336)    base=3700;;
    720)    base=6400;;
    *)      base=4000;;
  esac
  case ${MODEL:-} in
    MICN) echo $base;;
    *)    local v=$(( base * 7 / 10 )); [ $v -lt 2000 ] && v=2000; echo $v;;
  esac
}

with_reservation() {  # $1=need_mb  $2..=command
  local need=$1; shift
  local free pid base_used used waited=0
  exec 7>"$RES_FILE.lock"
  flock 7
  while :; do
    free=$(gpu_mem free)
    if [ -n "$free" ] && [ "$free" -ge $((need + 2000)) ]; then break; fi
    flock -u 7; sleep 5; flock 7
  done
  base_used=$(gpu_mem used)
  "$@" &
  pid=$!
  while [ $waited -lt ${HOLD_MAX:-12} ]; do
    sleep 2; waited=$((waited + 2))
    used=$(gpu_mem used)
    [ -n "$used" ] && [ $((used - base_used)) -ge $((need / 2)) ] && break
    kill -0 $pid 2>/dev/null || break
  done
  flock -u 7; exec 7>&-
  wait $pid
  return $?
}

run_one() {  # $1=gpu $2=method $3=seed $4=ds $5=h
  local G=${GPU:-$1} M=$2 S=$3 DS=$4 H=$5
  local CKPT=./checkpoints/${MODEL}/${DS}_${H}/seed${S}
  local RES=./results/${M}/${MODEL}/${DS}_${H}/seed${S}
  [ -f "${RES}/.done" ] && return 0
  [ -f "${CKPT}/checkpoint_best.pth" ] || return 0
  local EXTRA=""
  case $M in
    COSA_F) EXTRA="TTA.COSA.PAAS False TTA.COSA.PARTIAL_ADAPT False TTA.COSA.VAR_WISE_GATING False";;
    COSA_P) EXTRA="TTA.COSA.PAAS True TTA.COSA.PARTIAL_ADAPT False TTA.COSA.VAR_WISE_GATING False";;
    TAFAS)  EXTRA="TTA.TAFAS.GATING_INIT 0.01";;
    PETSA)  EXTRA="TTA.PETSA.GATING_INIT 0.01 TTA.PETSA.RANK 16 TTA.PETSA.LOSS_ALPHA 0.1";;
    ADAPT_Z) EXTRA="TTA.ADAPT_Z.STRICT True";;
  esac
  local LOG=${LOGD}/${M}_${MODEL}_${DS}_${H}_s${S}.log
  with_reservation "$(need_mb $H)" \
  env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    CUDA_VISIBLE_DEVICES=${G} \
  $PY main.py \
    DATA.BASE_DIR ./data/ DATA.NAME ${DS} DATA.PRED_LEN ${H} \
    MODEL.NAME ${MODEL} MODEL.pred_len ${H} \
    SEED ${S} \
    TRAIN.ENABLE False TRAIN.CHECKPOINT_DIR ${CKPT} \
    TTA.ENABLE True \
    TTA.SOLVER.BASE_LR 0.001 TTA.SOLVER.WEIGHT_DECAY 0.0001 \
    ${EXTRA} \
    TEST.ENABLE False RESULT_DIR ./results/${M}/ > "$LOG" 2>&1
  local code=$?
  local mse=$(grep -o '"test_mse": [0-9.e+-]*' "$LOG" | tail -1 | awk '{print $2}')
  echo "${S},${DS},${H},${MODEL},${M},${mse:-NaN},exit${code}" >> "$CSV"
  if [ $code -eq 0 ] && [ -n "$mse" ]; then mkdir -p "$RES" && touch "${RES}/.done"; fi
}
export -f run_one need_mb with_reservation gpu_mem
export MODEL PY LOGD CSV
export GPU_ID RES_FILE
export GPU=${GPU:-}

i=0
for S in 0 1 2; do
  for M in $SEL_M; do
    for DS in ETTh1 ETTh2 ETTm1 ETTm2 exchange_rate weather; do
      for H in $SEL_H; do
        echo "$((i % 2)) $M $S $DS $H"
        i=$((i+1))
      done
    done
  done
done | xargs -P "$PAR" -n 5 bash -c 'run_one "$0" "$1" "$2" "$3" "$4"'
echo "[bl] ALL DONE  MODEL=${MODEL}  PAR=${PAR}  M=${SEL_M}  H=${SEL_H}"
