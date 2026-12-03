import glob, os, csv
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
CF = os.path.abspath(os.path.join(HERE, '..', '..'))
ROOT = os.path.join(CF, 'repro', 'results')
SUMMARY = os.path.join(ROOT, 'summary_all.csv')
MS = ['TAFAS', 'PETSA', 'COSA_F', 'COSA_P', 'ADAPT_Z']
MODELS = ['DLinear', 'iTransformer', 'PatchTST', 'FreTS', 'MICN']
DS = ['ETTh1', 'ETTh2', 'ETTm1', 'ETTm2', 'exchange_rate', 'weather']
HS = [96, 192, 336, 720]

data = defaultdict(dict)          # (model,ds,h,method) -> {seed: mse}
for f in glob.glob(os.path.join(ROOT, 'results_*.csv')):
    for r in csv.reader(open(f)):
        if len(r) < 7 or r[5] in ('NaN', '') or r[6] not in ('exit0', ''):
            continue
        try:
            seed, ds, h, model, method, mse = int(r[0]), r[1], int(r[2]), r[3], r[4], float(r[5])
        except ValueError:
            continue
        if model in MODELS and method in MS:
            data[(model, ds, h, method)][seed] = mse

import numpy as np
base = defaultdict(dict)          # (model,ds,h) -> {seed: mse}
for model in MODELS:
    for ds in DS:
        for h in HS:
            for s in range(3):
                p = os.path.join(CF, 'results', model, f'{ds}_{h}', f'seed{s}', 'test_mse.npy')
                if os.path.exists(p):
                    base[(model, ds, h)][s] = float(np.load(p))

# Fallback: the per-seed BASE npy files were removed during cleanup; keep the
# BASE rows from the previous summary so a rerun does not silently drop them.
if not base and os.path.exists(SUMMARY):
    for r in csv.DictReader(open(SUMMARY)):
        if r['method'] != 'BASE':
            continue
        for s in range(3):
            v = r['seed%d' % s]
            if v not in ('', 'NaN', 'nan'):
                base[(r['model'], r['dataset'], int(r['horizon']))][s] = float(v)

# EPA rows come from the per-seed npy files under results/EPA/.
epa = defaultdict(dict)           # (model,ds,h) -> {seed: mse}
for model in MODELS:
    for ds in DS:
        for h in HS:
            for s in range(3):
                p = os.path.join(CF, 'results', 'EPA', model, f'{ds}_{h}', f'seed{s}', 'test_mse.npy')
                if os.path.exists(p):
                    epa[(model, ds, h)][s] = float(np.load(p))


def _row(model, ds, h, name, d):
    vals = [d[s] for s in sorted(d)]
    mean = sum(vals) / len(vals)
    std = (sum((v - mean) ** 2 for v in vals) / len(vals)) ** 0.5
    return [model, ds, h, name, len(vals),
            round(d.get(0, float('nan')), 6), round(d.get(1, float('nan')), 6),
            round(d.get(2, float('nan')), 6), round(mean, 6), round(std, 6)]


with open(SUMMARY, 'w', newline='') as fh:
    w = csv.writer(fh)
    w.writerow(['model', 'dataset', 'horizon', 'method', 'n_seeds', 'seed0', 'seed1', 'seed2', 'mse_mean', 'mse_std'])
    for model in MODELS:
        for ds in DS:
            for h in HS:
                rows = []
                if base.get((model, ds, h)):
                    rows.append(_row(model, ds, h, 'BASE', base[(model, ds, h)]))
                if epa.get((model, ds, h)):
                    rows.append(_row(model, ds, h, 'EPA', epa[(model, ds, h)]))
                for m in MS:
                    d = data.get((model, ds, h, m))
                    if d:
                        rows.append(_row(model, ds, h, m, d))
                rows.sort(key=lambda r: r[3])   # alphabetical within each cell
                for r in rows:
                    w.writerow(r)

print(f"{'method':14s}complete cells")
for m in MS:
    n = sum(1 for model in MODELS for ds in DS for h in HS if len(data.get((model, ds, h, m), {})) == 3)
    print(f"{m:14s}{n}/120")
n_epa = sum(1 for model in MODELS for ds in DS for h in HS if len(epa.get((model, ds, h), {})) == 3)
print(f"{'EPA':14s}{n_epa}/120")
n_base = sum(1 for model in MODELS for ds in DS for h in HS if len(base.get((model, ds, h), {})) == 3)
print(f"{'BASE':14s}{n_base}/120")
