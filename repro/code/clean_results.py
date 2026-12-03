"""Physically cleans results_bl_*.csv: drops failed rows (NaN / exit!=0 / non-positive
MSE) and duplicate rows. When a (seed, ds, h, model, method) key appears more than once
(append-only reruns), the last entry wins. Output is sorted by (model, ds, h, method,
seed) so that consolidate.py reads it deterministically.
"""
import csv
import glob
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(os.path.abspath(os.path.join(HERE, '..', '..')), 'repro', 'results')

files = sorted(f for f in glob.glob(os.path.join(ROOT, 'results_*.csv'))
               if 'summary' not in os.path.basename(f))

for f in files:
    rows = list(csv.reader(open(f)))
    best = {}
    for r in rows:
        if len(r) < 7:
            continue
        try:
            seed, h, mse = int(r[0]), int(r[2]), float(r[5])
        except ValueError:
            continue
        if r[6] not in ('exit0', ''):
            continue
        if not (mse == mse) or mse <= 0:
            continue
        best[(seed, r[1], h, r[3], r[4])] = r
    out = [best[k] for k in sorted(best, key=lambda k: (k[3], k[1], k[2], k[4], k[0]))]
    with open(f, 'w', newline='') as fh:
        csv.writer(fh).writerows(out)
    print(f'{os.path.basename(f):28s} {len(rows):5d} -> {len(out):5d}')
