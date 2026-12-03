# Copyright (c) 2025-present, Royal Bank of Canada.
# Copyright (c) 2025-present, Kim et al.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

##########################################################################################
# Code is originally from the TAFAS (https://arxiv.org/pdf/2501.04970.pdf) implementation
# from https://github.com/kimanki/TAFAS by Kim et al. which is licensed under 
# Modified MIT License (Non-Commercial with Permission).
# You may obtain a copy of the License at
#
#    https://github.com/kimanki/TAFAS/blob/master/LICENSE
#
###########################################################################################

import math
from yacs.config import CfgNode as CN


_C = CN()
# random seed number
_C.SEED = 0
# number of gpus per node
_C.VISIBLE_DEVICES = 0
# directory to save result txt file
_C.RESULT_DIR = 'results/'

_C.DATA_LOADER = CN()
_C.DATA_LOADER.NUM_WORKERS = 2
_C.DATA_LOADER.PIN_MEMORY = True

_C.DATA = CN()
_C.DATA.BASE_DIR = 'data/'
_C.DATA.NAME = 'weather'
_C.DATA.N_VAR = 21
_C.DATA.SEQ_LEN = 96
_C.DATA.LABEL_LEN = 48
_C.DATA.PRED_LEN = 96
_C.DATA.FEATURES = 'M'
_C.DATA.TIMEENC = 0
_C.DATA.FREQ = 'h'
_C.DATA.SCALE = "standard"  # standard, min-max
_C.DATA.TRAIN_RATIO = 0.7
_C.DATA.TEST_RATIO = 0.2
_C.DATA.DATE_IDX = 0
_C.DATA.TARGET_START_IDX = 0
_C.DATA.PERIOD_LEN = 24  # Used only when SAN is ENABLED
_C.DATA.STATION_TYPE = 'adaptive'  # Used only when SAN is ENABLED

_C.TRAIN = CN()
_C.TRAIN.ENABLE = False
_C.TRAIN.BATCH_SIZE = 128
_C.TRAIN.SHUFFLE = True
_C.TRAIN.DROP_LAST = True
# directory to save checkpoints
_C.TRAIN.CHECKPOINT_DIR = 'results/'
# path to checkpoint to resume training
# epoch period to evaluate on a validation set
_C.TRAIN.EVAL_PERIOD = 5
# iteration frequency to print progress meter
_C.TRAIN.PRINT_FREQ = 100
_C.TRAIN.BEST_METRIC_INITIAL = float("inf")
_C.TRAIN.BEST_LOWER = True

_C.VAL = CN()
_C.VAL.BATCH_SIZE = 256
_C.VAL.SHUFFLE = False
_C.VAL.DROP_LAST = False

_C.TEST = CN()
_C.TEST.ENABLE = True
_C.TEST.BATCH_SIZE = 256
_C.TEST.SHUFFLE = False
_C.TEST.DROP_LAST = False

_C.TTA = CN()
_C.TTA.ENABLE = False
_C.TTA.LABEL_DELAY = 0
# Unified protocol D(delta): delay-aware matured ground truth. A window's horizon is
# delivered at time t; the truth at absolute time tau is usable only at tau+1+delta,
# so a window is mature iff j <= t-H-delta. delta=0 is the strict matured-only setting
_C.TTA.MODULE_NAMES_TO_ADAPT = 'cali'  # used in the main table; delta>0 emulates annotation delay for the sensitivity study.
_C.TTA.SOLVER = CN()
_C.TTA.SOLVER.OPTIMIZING_METHOD = 'adam'
_C.TTA.SOLVER.BASE_LR = 0.001  # value from the official shell script (0.005 diverges)
_C.TTA.SOLVER.WEIGHT_DECAY = 0.0001
_C.TTA.SOLVER.MOMENTUM = 0.9
_C.TTA.SOLVER.NESTEROV = True
_C.TTA.SOLVER.DAMPENING = 0.0
_C.TTA.TAFAS = CN()
_C.TTA.TAFAS.PAAS = True
_C.TTA.TAFAS.PERIOD_N = 1
_C.TTA.TAFAS.BATCH_SIZE = 64
_C.TTA.TAFAS.STEPS = 1
_C.TTA.TAFAS.ADJUST_PRED = True
_C.TTA.TAFAS.POGT = False
# Unified protocol: False = matured-only (adapt only on matured full GT; current batch is pure forward)
# True = the official POGT (point-wise delivery, position-level partial GT); used only to reproduce official numbers
_C.TTA.TAFAS.CALI_MODULE = True
_C.TTA.TAFAS.GATING_INIT = 0.01
_C.TTA.TAFAS.HIDDEN_DIM = 128
_C.TTA.TAFAS.GCM_VAR_WISE = True

## Efficient
_C.TTA.PETSA = CN()
_C.TTA.PETSA.PAAS = True
_C.TTA.PETSA.PERIOD_N = 1
_C.TTA.PETSA.BATCH_SIZE = 64
_C.TTA.PETSA.STEPS = 1
_C.TTA.PETSA.ADJUST_PRED = True
_C.TTA.PETSA.POGT = False
# Unified protocol: False = matured-only; True = official POGT (for reproducing official numbers)
_C.TTA.PETSA.CALI_MODULE = True
_C.TTA.PETSA.GATING_INIT = 0.01
_C.TTA.PETSA.HIDDEN_DIM = 128
_C.TTA.PETSA.GCM_VAR_WISE = True
_C.TTA.PETSA.RANK = 16
_C.TTA.PETSA.LOSS_ALPHA = 0.1

## Proposed
_C.TTA.COSA = CN()
_C.TTA.COSA.BATCH_SIZE = 48  # official cosa.sh
_C.TTA.COSA.STEPS = 3  # official cosa.sh
_C.TTA.COSA.BUFFER_CONTEXT_SIZE = 10  # official cosa.sh

# Fast Adaptation Optimization Settings
_C.TTA.COSA.FAST_ADAPTATION = True              # Enable fast adaptation optimization
_C.TTA.COSA.ADAPTIVE_LR = True                  # Enable adaptive learning rate adjustment
_C.TTA.COSA.MAX_LR = 0.005                      # Maximum learning rate
_C.TTA.COSA.MIN_LR = 0.0001                     # Minimum learning rate
_C.TTA.COSA.CONVERGENCE_THRESHOLD = 1e-4        # Early stopping convergence threshold
_C.TTA.COSA.VAR_WISE_GATING = True              # Enable variable-wise gating
_C.TTA.COSA.PER_BATCH_LR_RESET = True           # Reset learning rate at the start of each batch

# CSV Export Settings
_C.TTA.COSA.SAVE_CSV = False                    # Enable detailed CSV export of predictions
_C.TTA.COSA.SAVE_PAAS_CSV = False               # Enable CSV export of PAAS batch size information
_C.TTA.COSA.PAAS = True  # official cosa.sh
_C.TTA.COSA.PERIOD_N = 1

_C.TTA.COSA.POGT = True                         # Replay each batch on its full horizon once observed
_C.TTA.COSA.PARTIAL_ADAPT = False
# Unified protocol: position-level partial-GT adaptation disabled; POGT=True (replay matured full GT) kept
_C.TTA.COSA.PARTIAL_STEPS = 0                   # Steps for partial adaptation (0 -> reuse STEPS)
_C.TTA.COSA.ADJUST_PRED = True                  # Splice post-partial-adaptation suffix into the emitted pred (TAFAS default)
_C.TTA.COSA.L2_REG = 1e-4                       # L2 penalty on adapter params during adaptation

# ---- EPA: Expert-Pool Adaptation ----
_C.TTA.EPA = CN()
_C.TTA.EPA.BATCH_SIZE = 8  # batch size: 8 windows (denser scoring learns faster; refit every 8 batches = 64 windows)
_C.TTA.EPA.LAM = 0.03  # ridge regularization: lambda = LAM * trace / dim (relative to the trace, scale-free)
_C.TTA.EPA.ETA = 150.0  # Hedge temperature

_C.TTA.EPA.DF = 0.9  # slow-ledger discount (expert-level selection, memory ~10 batches; forms the time-scale split with gamma)
_C.TTA.EPA.DFF = 0.7  # fast-ledger discount (gamma allocation, memory ~3 batches: local signal quality)
_C.TTA.EPA.PHASE_MIN = 512  # minimum number of observed windows before the phase period is estimated
_C.TTA.EPA.USE_PHASE = True  # phase features on/off (off = only the no-phase expert)
_C.TTA.EPA.GAMMAS = '0.25,0.4,0.55,0.75,1.0'  # trust levels: five levels beat two on all 6 datasets at batch 8
_C.TTA.EPA.RANK_K = 64  # low-rank basis size (first K DCT terms): feature dim independent of H -> linear cost

# Adapter Architecture
# 'Linear': single nn.Linear (the original COSA adapter).
# 'MLP'   : Linear -> Tanh -> Dropout(0.1) -> Linear, width HIDDEN_DIM.
_C.TTA.COSA.ADAPTER_TYPE = 'Linear'
_C.TTA.COSA.HIDDEN_DIM = 64                     # Hidden width, used by ADAPTER_TYPE='MLP' only

## ADAPT-Z (ICLR 2026): official public settings (iTransformer backbone)
_C.TTA.ADAPT_Z = CN()
# ADAPT_Z here is a source-free re-implementation of the official mechanism (STRICT=True):
# no train warm-up, no backbone projection update; only matured test-stream windows are used.
_C.TTA.ADAPT_Z.Z_LOC = 2  # official main config: z injected at the output of encoder layer 2
_C.TTA.ADAPT_Z.BATCH = 64  # official max(batch, batch_size2); this framework's TTA batch is used
#   (1) skip source-domain warm-up; adapter last layer zero-initialized (z=0 -> output = frozen baseline);
#   (2) do not update the backbone projection; update the adapter only.
# set False to reproduce the official version (warm-up + projection fine-tuning, not source-free).
_C.TTA.ADAPT_Z.STRICT = True
_C.TTA.ADAPT_Z.ONLINE_LR = 0.00003  # official optimizer2 (projection)
_C.TTA.ADAPT_Z.ADAPTER_LR = 0.001  # official warm-up adapter lr; reused during the online phase




_C.MODEL = CN()
_C.MODEL.NAME = 'iTransformer'
_C.MODEL.task_name = 'long_term_forecast'
_C.MODEL.seq_len = _C.DATA.SEQ_LEN 
_C.MODEL.label_len = _C.DATA.LABEL_LEN # Not needed in iTransformer
_C.MODEL.pred_len = _C.DATA.PRED_LEN 
_C.MODEL.e_layers = 4
_C.MODEL.d_layers = 1 # Not needed in iTransformer
_C.MODEL.factor = 3 # Not used in iTransformer Full Attention. Used in Prob Attention (probabilistic attention) in informer
_C.MODEL.enc_in = _C.DATA.N_VAR # Used only in classification
_C.MODEL.dec_in = _C.DATA.N_VAR # Not needed in iTransformer
_C.MODEL.c_out = _C.DATA.N_VAR # Not needed in iTransformer
_C.MODEL.d_model = 512 # embedding dimension
_C.MODEL.d_ff = 512  # feedforward dimension d_model -> d_ff -> d_model
_C.MODEL.moving_avg = 25
_C.MODEL.output_attention = False # whether the attention weights are returned by the forward method of the attention class
_C.MODEL.dropout = 0.1
_C.MODEL.n_heads = 8
_C.MODEL.activation = 'gelu'
_C.MODEL.channel_independence = True
_C.MODEL.METRIC_NAMES = ('MAE',)
_C.MODEL.LOSS_NAMES = ('MSE',)
_C.MODEL.embed = 'timeF'
_C.MODEL.freq = 'h'
_C.MODEL.ignore_stamp = False
# OLS params
_C.MODEL.instance_norm = True
_C.MODEL.individual = False
_C.MODEL.alpha = 0.000001

_C.NORM_MODULE = CN()
_C.NORM_MODULE.ENABLE = False  # NST
_C.NORM_MODULE.NAME = 'SAN'  # SAN, RevIN

_C.SAN = CN()
_C.SAN.RESULT_DIR = 'results/station/'
_C.SAN.TRAIN = CN()
_C.SAN.TRAIN.CHECKPOINT_DIR = 'results/station/'
_C.SAN.SOLVER = CN()
_C.SAN.SOLVER.OPTIMIZING_METHOD = 'adam'
_C.SAN.SOLVER.START_EPOCH = 0
_C.SAN.SOLVER.MAX_EPOCH = 10
_C.SAN.SOLVER.BASE_LR = 0.001
_C.SAN.SOLVER.WEIGHT_DECAY = 0.0001
_C.SAN.SOLVER.MOMENTUM = 0.9
_C.SAN.SOLVER.NESTEROV = True
_C.SAN.SOLVER.DAMPENING = 0.0
_C.SAN.SOLVER.LR_POLICY = 'cosine'
_C.SAN.SOLVER.COSINE_END_LR = 0.0
_C.SAN.SOLVER.COSINE_AFTER_WARMUP = False
_C.SAN.SOLVER.WARMUP_EPOCHS = 0
_C.SAN.SOLVER.WARMUP_START_LR = 0.001

_C.REVIN = CN()
_C.REVIN.EPS = 1e-5
_C.REVIN.AFFINE = True
_C.REVIN.RESULT_DIR = 'results/revin/'
_C.REVIN.TRAIN = CN()
_C.REVIN.TRAIN.CHECKPOINT_DIR = 'results/revin/'


_C.SOLVER = CN()
_C.SOLVER.START_EPOCH = 0
_C.SOLVER.MAX_EPOCH = 30
_C.SOLVER.OPTIMIZING_METHOD = 'adam'
_C.SOLVER.BASE_LR = 0.0001
_C.SOLVER.WEIGHT_DECAY = 0.0001
_C.SOLVER.MOMENTUM = 0.9
_C.SOLVER.NESTEROV = True
_C.SOLVER.DAMPENING = 0.0
_C.SOLVER.LR_POLICY = 'cosine'
_C.SOLVER.COSINE_END_LR = 0.0
_C.SOLVER.COSINE_AFTER_WARMUP = False
_C.SOLVER.WARMUP_EPOCHS = 0
_C.SOLVER.WARMUP_START_LR = 0.001


def get_cfg_defaults():

    return _C.clone()


def get_norm_module_cfg(cfg):
    return getattr(cfg, cfg.NORM_MODULE.NAME.upper())


def get_norm_method(cfg):
    assert cfg.NORM_MODULE.NAME in ('RevIN', 'SAN')
    norm_method = cfg.NORM_MODULE.NAME if cfg.NORM_MODULE.ENABLE else 'NST'
    return norm_method
