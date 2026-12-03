"""Residual decomposability statistics for the estimable-bias assumption.

For every (backbone, dataset, horizon) configuration this script streams the
frozen forecaster over the test split (no adaptation, no future information)
and measures how much of the residual can be explained by a slowly varying
per-(h, c) level:

    r_t          = y_t - f(x_t)                       (frozen residual window)
    m_t          = mean(r_{t-W}, ..., r_{t-1})         (matured evidence only)
    share_bias   = 1 - sum_t ||r_t - m_t||^2 / sum_t ||r_t||^2

`share_bias` is the fraction of residual energy that a plain level correction
could remove; it is an upper bound for the family of corrections that only
uses matured residuals, and therefore tests the paper's core assumption.
"""

import argparse
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from collections import deque

import numpy as np
import torch

from models.build import build_model, load_best_model, build_norm_module
from utils.parser import parse_args, load_config
from datasets.build import update_cfg_from_dataset
from datasets.loader import get_test_dataloader
from utils.misc import set_devices, prepare_inputs
from models.forecast import forecast
from config import get_norm_module_cfg


def main():
    args = parse_args()
    cfg = load_config(args)
    update_cfg_from_dataset(cfg, cfg.DATA.NAME)
    set_devices(cfg.VISIBLE_DEVICES)

    model = build_model(cfg)
    model = load_best_model(cfg, model)
    norm_module = None
    if cfg.NORM_MODULE.ENABLE:
        norm_module = build_norm_module(cfg)
        norm_module = load_best_model(get_norm_module_cfg(cfg), norm_module)

    cfg.TEST.BATCH_SIZE = 64
    cfg.DATA_LOADER.NUM_WORKERS = 0
    loader = get_test_dataloader(cfg)

    H = cfg.DATA.PRED_LEN
    C = cfg.DATA.N_VAR
    W = int(os.environ.get("RES_WINDOW", "8"))

    hist = deque(maxlen=W)
    ss_tot = 0.0
    ss_res = 0.0
    n_eval = 0
    lag_num = 0.0
    lag_den = 0.0
    prev = None

    for inputs in loader:
        enc, enc_s, dec, dec_s = prepare_inputs(inputs)
        pred, gt = forecast(cfg, (enc, enc_s, dec, dec_s), model, norm_module)
        pred = pred.detach().cpu().numpy().astype(np.float64)
        gt = gt.detach().cpu().numpy().astype(np.float64)
        r = gt - pred

        for t in range(r.shape[0]):
            rt = r[t]
            if len(hist) == W:
                m = np.mean(np.asarray(hist), axis=0)
                d = rt - m
                ss_tot += float((rt ** 2).sum())
                ss_res += float((d ** 2).sum())
                n_eval += 1
            if prev is not None:
                a, b = rt.ravel(), prev.ravel()
                a = a - a.mean()
                b = b - b.mean()
                lag_num += float((a * b).sum())
                lag_den += float(np.sqrt((a ** 2).sum() * (b ** 2).sum()))
            prev = rt
            hist.append(rt)

    share = 1.0 - ss_res / max(ss_tot, 1e-12)
    lag1 = lag_num / max(lag_den, 1e-12)
    out = {
        'model': cfg.MODEL.NAME,
        'dataset': cfg.DATA.NAME,
        'horizon': H,
        'seed': cfg.SEED,
        'share_bias': round(share, 4),
        'lag1': round(lag1, 4),
        'n_eval': n_eval,
    }
    print(",".join(str(v) for v in out.values()))
    path = os.environ.get('RES_OUT', 'repro/results/residual_stats.csv')
    os.makedirs(os.path.dirname(path), exist_ok=True)
    header = not os.path.exists(path)
    with open(path, 'a', newline='') as f:
        w = csv.writer(f)
        if header:
            w.writerow(list(out.keys()))
        w.writerow(list(out.values()))


if __name__ == '__main__':
    main()
