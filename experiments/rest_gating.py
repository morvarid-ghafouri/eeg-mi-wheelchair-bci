"""Confidence-gated two-stage decoding with a rest class (wheelchair 'no command' state).

    python -m experiments.rest_gating <dataset> [n_jobs]
Classes: left hand, right hand, feet, rest. Window 0.5-2.5 s, 9-band FB-TS+LR+RA, C chosen by CV on
the training part.
  FLAT    one 4-class model
  GATED   stage 1 rest-vs-MI, stage 2 three MI classes (trained on MI trials only);
          P = [p_rest, (1 - p_rest) * p_k]; rest is output when p_rest >= t, t chosen on out-of-fold
          training probabilities (maximum 4-class accuracy, t in 0.3..0.7)
Reports accuracy, kappa (p_e = 0.25), rest recall and the fraction of rest trials that produced a
movement command (false activations). Writes reports/tables/external/<dataset>_rest_gating.csv
"""
import os
import sys

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from eegmi.modern.decoders import align_session, ts_lr
from eegmi.modern.external import SUBJECTS, band_covs
from eegmi.modern.features import FB_BANDS

SEED = 0
CV = StratifiedKFold(5, shuffle=True, random_state=SEED)
GRID = (0.001, 0.01, 0.1)


def best_oof(C, y):
    best = (-1, None, None)
    for c in GRID:
        P = cross_val_predict(ts_lr(C=c, seed=SEED), C, y, cv=CV, method='predict_proba')
        a = np.mean(P.argmax(1) == np.searchsorted(np.unique(y), y))
        if a > best[0]:
            best = (a, c, P)
    return best


def metrics(y, yp):
    acc = np.mean(yp == y)
    rest = y == 3
    return dict(acc=acc, kappa=(acc - .25) / .75, rest_recall=np.mean(yp[rest] == 3),
                false_activation=np.mean(yp[rest] != 3), mi_as_rest=np.mean(yp[~rest] == 3))


def run(ds, s):
    C, y, tr, _ = band_covs(ds, s, (0.5, 2.5), FB_BANDS, 'oas', (0, 1, 2, 3))
    CT, CE = align_session(C[tr], 'ra'), align_session(C[~tr], 'ra')
    yT, yE = y[tr], y[~tr]
    rows = []
    _, c, _ = best_oof(CT, yT)
    flat = ts_lr(C=c, seed=SEED).fit(CT, yT)
    rows.append(dict(dataset=ds, subject=s, method='FLAT', **metrics(yE, flat.predict(CE))))
    # two stages
    r = (yT == 3).astype(int)
    _, c1, P1 = best_oof(CT, r)
    mi = yT != 3
    _, c2, P2 = best_oof(CT[mi], yT[mi])
    # out-of-fold stage-2 probabilities for all training trials (rest trials: model trained on MI folds)
    P2all = np.zeros((len(yT), 3))
    for a, b in CV.split(CT, yT):
        m2 = ts_lr(C=c2, seed=SEED).fit(CT[a][yT[a] != 3], yT[a][yT[a] != 3])
        P2all[b] = m2.predict_proba(CT[b])
    best = (-1, None)
    for t in np.arange(0.3, 0.71, 0.05):
        yp = np.where(P1[:, 1] >= t, 3, P2all.argmax(1))
        a = np.mean(yp == yT)
        if a > best[0] + 1e-12:
            best = (a, t)
    m1 = ts_lr(C=c1, seed=SEED).fit(CT, r)
    m2 = ts_lr(C=c2, seed=SEED).fit(CT[mi], yT[mi])
    yp = np.where(m1.predict_proba(CE)[:, 1] >= best[1], 3, m2.predict_proba(CE).argmax(1))
    rows.append(dict(dataset=ds, subject=s, method='GATED', threshold=round(best[1], 2), **metrics(yE, yp)))
    print(rows, flush=True)
    return rows


if __name__ == '__main__':
    ds = sys.argv[1]
    n_jobs = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    rows = [r for o in Parallel(n_jobs=n_jobs)(delayed(run)(ds, s) for s in SUBJECTS[ds][:int(os.environ.get("EEGMI_MAX_SUBJECTS", 10**6))]) for r in o]
    d = pd.DataFrame(rows)
    d.to_csv(f'reports/tables/external/{ds}_rest_gating.csv', index=False)
    print(d.groupby('method')[['acc', 'kappa', 'rest_recall', 'false_activation', 'mi_as_rest']].mean().round(3))
