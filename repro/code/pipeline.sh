#!/bin/bash
# ============================================================================
# End-to-end pipeline: backbone training and baselines run in parallel, one process
#   - single instance (flock)
#   - training worker: fills checkpoints serially (one at a time to avoid OOM), up to 4 rounds
# ============================================================================
set -u
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
CF=$ROOT
RP=$ROOT/repro
PY=${PYTHON:-$( [ -x "$ROOT/venv/bin/python" ] && echo "$ROOT/venv/bin/python" || echo python3 )}
LOG=/tmp/pipeline.log
mkdir -p "$RP/logs"

export CUDA_VISIBLE_DEVICES=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

PGID=$(ps -o pgid= -p $$ | tr -d ' ')
cleanup() {
  echo "[pipe] cleanup pgid=$PGID $(date +%H:%M:%S)"
  pkill -TERM -g "$PGID" 2>/dev/null
  sleep 3
  pkill -KILL -g "$PGID" 2>/dev/null
}
trap cleanup EXIT INT TERM

exec 9>/tmp/pipeline.lock
if ! flock -n 9; then echo "[pipe] another instance is running"; exit 0; fi

exec >>"$LOG" 2>&1
echo ""
echo "==================== pipeline v2 start $(date '+%F %T') pgid=$PGID ===================="

BB=(PatchTST FreTS MICN DLinear iTransformer)
DATASETS=(ETTh1 ETTh2 ETTm1 ETTm2 exchange_rate weather)
HORIZONS=(96 192 336 720)
SEEDS=(0 1 2)

free_mb() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 0 2>/dev/null || echo 0; }
calc_par() {
  local f p
  f=$(free_mb); p=$(( f / 1800 ))
  [ "$p" -lt 2 ] && p=2
  [ "$p" -gt 10 ] && p=10
  echo "$p"
}
gap_count() {
  local n=0 MD S DS H
  for MD in "${BB[@]}"; do for S in "${SEEDS[@]}"; do
    for DS in "${DATASETS[@]}"; do for H in "${HORIZONS[@]}"; do
      [ -f "$CF/checkpoints/$MD/${DS}_${H}/seed$S/checkpoint_best.pth" ] || n=$((n+1))
    done; done
  done; done
  echo "$n"
}
done_count() { ls "$CF"/results/*/"$1"/*/seed*/.done 2>/dev/null | wc -l; }

train_worker() {
  local MD S DS H
  for _pass in 1 2 3 4; do
    local any=0
    for MD in "${BB[@]}"; do for S in "${SEEDS[@]}"; do
      for DS in "${DATASETS[@]}"; do for H in "${HORIZONS[@]}"; do
        [ -f "$CF/checkpoints/$MD/${DS}_${H}/seed$S/checkpoint_best.pth" ] && continue
        any=1
        echo "[train] START $MD $DS/$H s$S  $(date +%H:%M:%S)"
        ( cd "$CF" && "$PY" main.py \
            DATA.BASE_DIR ./data/ DATA.NAME "$DS" DATA.PRED_LEN "$H" \
            MODEL.NAME "$MD" MODEL.pred_len "$H" SEED "$S" \
            TRAIN.ENABLE True TRAIN.CHECKPOINT_DIR "./checkpoints/$MD/${DS}_${H}/seed$S" \
            > "$RP/logs/train_${MD}_${DS}_${H}_s${S}.log" 2>&1 ) \
          && echo "[train] OK $MD $DS/$H s$S" \
          || echo "[train] FAIL $MD $DS/$H s$S (see repro/logs)"
      done; done
    done; done
    [ "$any" -eq 0 ] && break
    echo "[train] pass $_pass complete, gaps=$(gap_count)"
  done
  echo "[train] WORKER DONE $(date +%H:%M:%S)"
}

train_worker &
TRAIN_PID=$!
echo "[pipe] training worker pid=$TRAIN_PID (background)"

for MD in FreTS PatchTST MICN DLinear iTransformer; do
  P=10
  for pass in 1 2 3; do
    b=$(done_count "$MD")
    echo "[pipe] $MD pass $pass: $b/432 PAR=$P $(free_mb)MB $(date +%H:%M:%S)"
    [ "$b" -ge 432 ] && break
    GPU=0 bash "$RP/code/run_baselines.sh" "$MD" "$P"
    a=$(done_count "$MD")
    echo "[pipe] $MD pass $pass done: $a/432"
    if [ "$a" -le "$b" ]; then
      P=4
      echo "[pipe] PAR -> $P"
      [ "$pass" -ge 2 ] && break
    fi
  done
done

wait $TRAIN_PID
echo "[pipe] =====  $(date '+%F %T') ====="
"$PY" - "$CF" <<'PYEOF'
import glob, os, sys
CF = sys.argv[1]
MODELS = ['DLinear', 'iTransformer', 'FreTS', 'PatchTST', 'MICN']
METHODS = ['COSA_F', 'COSA_P', 'TAFAS', 'PETSA', 'ADAPT_Z']
print(f"{'model':14s}" + "".join(f"{m:>10s}" for m in METHODS) + f"{'ckpt':>9s}")
for M in MODELS:
    row = f"{M:14s}"
    for m in METHODS:
        row += f"{len(glob.glob(os.path.join(CF,'results',m,M,'*','seed*','.done'))):>7d}/72"
    row += f"{len(glob.glob(os.path.join(CF,'checkpoints',M,'*','seed*','checkpoint_best.pth'))):>6d}/72"
    print(row)
PYEOF
echo "[pipe] ALL DONE"
