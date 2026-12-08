"""Deep decoders on BCI Competition IV 2a (train T -> test E), one job per call.

    python -m experiments.deep_2a MODEL ALIGN SEED THREADS SUBJECTS...
    e.g. python -m experiments.deep_2a EEGNet ea 0 4 1 2 3

ALIGN is 'none' or 'ea'. Each finished (model, align, seed, subject) is written to
cache/deep/<model>_<align>_s<seed>_A0x.npz, so interrupted runs resume.
"""
import os
import sys
import time
import warnings

import numpy as np

from eegmi.modern.deep import train_and_test
from eegmi.modern.evaluate import kappa

warnings.filterwarnings('ignore')

if __name__ == '__main__':
    model, align, seed, threads = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    subjects = [int(s) for s in sys.argv[5:]] or range(1, 10)
    os.makedirs('cache/deep', exist_ok=True)
    for s in subjects:
        f = f'cache/deep/{model}_{align}_s{seed}_A{s:02d}.npz'
        if os.path.exists(f):
            continue
        t0 = time.time()
        r = train_and_test(model, s, None if align == 'none' else align, seed, threads)
        acc = float(np.mean(r['y_true'] == r['y_pred']))
        np.savez(f, **r, acc=acc, seconds=time.time() - t0)
        print(f'{model:14s} {align:4s} seed{seed} A{s:02d} kappa={kappa(acc):.3f} acc={acc:.3f} '
              f'train_acc={r["train_acc"]:.3f} {time.time() - t0:.0f}s', flush=True)
