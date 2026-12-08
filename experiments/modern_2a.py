"""Classical and Riemannian decoders on BCI Competition IV 2a (train T -> test E).

    python -m experiments.modern_2a [n_jobs]

Writes reports/tables/per_subject_classical.csv and cache/pred_classical.pkl.
"""
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from eegmi.modern.features import band_covs, FB_BANDS, MU_BETA, WINDOWS
from eegmi.modern.decoders import align_session, fbcsp, mdm, ts_lr, ts_svm
from eegmi.modern.evaluate import select_and_test

SEED = 0
METHODS = {
    # name: (bands, factory, grid)
    'FBCSP':     (FB_BANDS, lambda **p: fbcsp(seed=SEED, **p), [dict(k=k) for k in (8, 16, 32)]),
    'MDM':       (MU_BETA,  lambda **p: mdm(), [dict()]),
    'TS+LR':     (MU_BETA,  lambda **p: ts_lr(seed=SEED, **p), [dict(C=c) for c in (0.01, 0.1, 1.0)]),
    'TS+SVM':    (MU_BETA,  lambda **p: ts_svm(seed=SEED, **p), [dict(C=c) for c in (0.001, 0.01, 0.1)]),
    'FB-TS+LR':  (FB_BANDS, lambda **p: ts_lr(seed=SEED, **p), [dict(C=c) for c in (0.001, 0.01, 0.1)]),
}
ALIGN = {'': None, '+RA': 'ra'}  # RA = Riemannian re-centering of each session (unsupervised)


def run_subject(s):
    rows, preds = [], {}
    for name, (bands, factory, grid) in METHODS.items():
        for suffix, mode in ALIGN.items():
            if name == 'FBCSP' and mode == 'ra':
                suffix, mode = '+EA', 'ea'   # Euclidean alignment for the CSP baseline
            t0 = time.time()

            def get(sess, w, bands=bands, mode=mode):
                C, y, _ = band_covs(s, sess, w, bands)
                return align_session(C, mode), y

            r = select_and_test(lambda w: get('T', w), lambda w: get('E', w), factory, grid,
                                WINDOWS, seed=SEED)
            m = name + suffix
            preds[m] = (r['y_true'], r['y_pred'])
            rows.append(dict(subject=s, method=m, acc=r['acc'], kappa=r['kappa'], cv_acc_T=r['cv_acc'],
                             window=f"{r['window'][0]}-{r['window'][1]}", params=str(r['params']),
                             seconds=round(time.time() - t0, 1)))
            print(f"A{s:02d} {m:14s} kappa={r['kappa']:.3f} acc={r['acc']:.3f} cv={r['cv_acc']:.3f} "
                  f"w={r['window']} p={r['params']}", flush=True)
    return rows, preds


if __name__ == '__main__':
    n_jobs = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    out = Parallel(n_jobs=n_jobs)(delayed(run_subject)(s) for s in range(1, 10))
    rows = [r for o in out for r in o[0]]
    preds = {(s + 1, m): v for s, o in enumerate(out) for m, v in o[1].items()}
    os.makedirs('reports/tables', exist_ok=True); os.makedirs('cache', exist_ok=True)
    pd.DataFrame(rows).to_csv('reports/tables/per_subject_classical.csv', index=False)
    with open('cache/pred_classical.pkl', 'wb') as f:
        pickle.dump(preds, f)
    print(pd.DataFrame(rows).pivot(index='subject', columns='method', values='kappa').round(3))
