"""Optional 5-class variant (4 MI classes + rest) on BCI Competition IV 2a, T -> E.

MI epochs: 0.5-2.5 s after the cue. Rest epochs: the 2-s fixation-cross period before the cue
(t = 0-2 s of each trial; the subject is idle but expecting a cue, so this is an approximation
of a true rest state). Kappa uses p_e = 0.2.

    python -m experiments.rest_5class [n_jobs]
"""
import os
import sys

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from eegmi.modern.features import band_covs, FB_BANDS, MU_BETA
from eegmi.modern.decoders import align_session, fbcsp, ts_lr
from eegmi.modern.evaluate import select_and_test

W = ((0.5, 2.5),)
METHODS = {
    'FBCSP':    (FB_BANDS, lambda **p: fbcsp(**p), [dict(k=k) for k in (8, 16, 32)]),
    'TS+LR':    (MU_BETA, lambda **p: ts_lr(**p), [dict(C=c) for c in (0.01, 0.1, 1.0)]),
    'FB-TS+LR': (FB_BANDS, lambda **p: ts_lr(**p), [dict(C=c) for c in (0.001, 0.01, 0.1)]),
}


def run_subject(s):
    rows = []
    for name, (bands, factory, grid) in METHODS.items():
        for suffix, mode in (('', None), ('+RA', 'ra')):
            if name == 'FBCSP' and mode:
                suffix, mode = '+EA', 'ea'

            def get(sess, w, bands=bands, mode=mode):
                C, y, _ = band_covs(s, sess, w, bands, rest=True)
                return align_session(C, mode), y
            r = select_and_test(lambda w: get('T', w), lambda w: get('E', w), factory, grid, W)
            cm = pd.crosstab(pd.Series(r['y_true']), pd.Series(r['y_pred'])).reindex(index=range(5), columns=range(5), fill_value=0).values
            rows.append(dict(subject=s, method=name + suffix, acc=r['acc'], kappa=r['kappa'],
                             rest_recall=cm[4, 4] / cm[4].sum(),
                             mi_called_rest=cm[:4, 4].sum() / cm[:4].sum(), params=str(r['params'])))
            print(rows[-1], flush=True)
    return rows


if __name__ == '__main__':
    n_jobs = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    rows = [r for o in Parallel(n_jobs=n_jobs)(delayed(run_subject)(s) for s in range(1, 10)) for r in o]
    os.makedirs('reports/tables', exist_ok=True)
    df = pd.DataFrame(rows); df.to_csv('reports/tables/per_subject_5class_rest.csv', index=False)
    print(df.groupby('method')[['acc', 'kappa', 'rest_recall', 'mi_called_rest']].mean().round(3))
