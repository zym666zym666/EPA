# EPA: Expert-Pool Adaptation for Frozen Time Series Forecasters

Test-time adaptation (TTA) with **zero trainable parameters**. The frozen backbone is
never touched; a **closed-form expert pool** corrects its forecasts on the test stream —
no gradients, no optimizer state, no backpropagation.

> The test-time residual is decomposed into components by their evidence requirements:
> a **level shift** (one coefficient), a **linear drift** dependent on the observation
> window (a ridge map), and a **periodic phase drift** (ridge + phase column). Three
> experts cover them in the order in which matured ground truth accumulates. A
> **dual-scale weighting** decides, on a slow scale, which expert to trust, and on a
> fast scale, how much each variable should listen. The correction is mapped back onto
> the forecast horizon through a low-rank DCT basis, clipped pointwise, and added back
> to the frozen forecast.

Everything is estimated in **closed form** at test time, under a **source-free streaming
protocol**: deliver first, score later, update only from ground truth that has already
arrived (delayed by the forecast horizon *H*). Segments that have not yet matured never
enter the computation (causal).

## Results

5 backbones × 6 datasets × 4 horizons = **120 configurations** (3 seeds each, 360 runs),
compared cell by cell against five TTA adapters (COSA-F, COSA-P, TAFAS, PETSA,
ADAPT-Z) under the same strict protocol. Gain = MSE reduction vs the unadapted
backbone (BASE); the strongest single baseline is TAFAS.

| Backbone | EPA gain | Strongest single baseline | Wins |
|---|---|---|---|
| iTransformer | **+20.54%** | +3.23% | 24/24 |
| PatchTST     | **+19.18%** | +2.68% | 24/24 |
| DLinear      | **+18.60%** | +2.76% | 24/24 |
| FreTS        | **+17.23%** | +2.17% | 24/24 |
| MICN         | **+25.02%** | +4.01% | 24/24 |
| **Overall**  | **+20.11%** | +2.97% | **120/120** |

- EPA's average MSE is **19.55%** below that of the per-configuration best baseline
  (Wilcoxon signed-rank *p* = 1.97e-21, 120/120 wins over every baseline).
- The gain is positive for every configuration: the smallest across all 120 is **+7.2%**.
- These numbers are reproduced from `repro/results/summary_all.csv` (per-seed results
  included); the paper reports the same values.

## Repository layout

```
main.py               entry point (evaluates one configuration: backbone + dataset + horizon + seed)
trainer.py            backbone training loop
predictor.py          base (unadapted) streaming evaluation under the shared protocol
config.py             all options (yacs)
tta/                  EPA (epa.py) and baseline adapters (cosa, tafas, petsa, adapt_z)
models/               frozen backbones (DLinear, FreTS, iTransformer, MICN, PatchTST) + OLS/normalize
layers/               backbone building blocks
utils/                meters, masking, lr policy, misc
analysis/             residual_stats.py: orthogonal residual decomposition (estimable share)
repro/code/           one-command reproduction scripts (see below)
repro/results/        consolidated per-seed results (summary_all.csv, residual_stats.csv, per-baseline CSVs)
```

## Environment

Python 3.12; `torch` built for CUDA (see the comment in `requirements.txt`):

```bash
python -m venv venv && source venv/bin/activate
pip install torch==2.13.0 --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt
```

## Data

Six public benchmarks, one CSV per dataset under `data/<name>/<name>.csv`
(columns: `date`, then the variates; the loader uses the last column block as targets):

| Dataset | Source |
|---|---|
| ETTh1, ETTh2, ETTm1, ETTm2 | [ETT benchmark](https://github.com/zhouhaoyi/ETDataset) |
| exchange_rate, weather | [Autoformer repository](https://github.com/thuml/Autoformer) (same splits as the long-term-forecasting benchmark) |

Download the CSVs and place them as `data/ETTh1/ETTh1.csv`, ..., `data/weather/weather.csv`.

## Reproduction

```bash
# 1. train the five frozen backbones (fills checkpoints/)
bash repro/code/train_backbones.sh <shard 0|1>

# 2. full EPA grid: 5 backbones x 6 datasets x 4 horizons x 3 seeds (360 runs)
bash repro/code/run_epa.sh [parallel jobs]

# 3. the five TTA baselines under the same protocol
bash repro/code/run_baselines.sh

# 4. consolidate per-run outputs into repro/results/*.csv
python repro/code/consolidate.py

# 5. residual decomposition (estimable share; Table B.1/B.2 statistics)
python analysis/residual_stats.py
```

Notes:
- Baselines run with their official settings, retimed to the strict protocol
  (delay *H* -> evaluate -> update; matured ground truth only).
- Training and the baseline sweep can also be driven end-to-end by `repro/code/pipeline.sh`.

## License

Original EPA code is MIT — see [LICENSE](LICENSE). Baseline adapters under `tta/` are adapted
from their original implementations and keep their upstream licenses (see file headers).
