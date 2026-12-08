"""v0.2 improvements on BCI IV 2a, strict T -> E (everything selected by CV on T only).

    python -m experiments.improve_2a [n_jobs]

Candidates (all with per-session Riemannian re-centering / Euclidean alignment):
  FB-TS+ (auto)  : per subject, CV on T chooses among
                   - covariance estimator  {oas, lwf}
                   - window                {0.5-3.5, 0.5-4.0} or two windows {0.5-2.5 + 2.0-4.0}
                   (grid reduced for the CPU budget: regularised SCM and the 0.5-2.5 s window, chosen for
                    only 1/9 subjects in modern_2a, were dropped)
                   - band set              {9 x 4 Hz} or {9 x 4 Hz + 8-30 Hz}
                   - C                     {0.001, 0.01, 0.1}
  ENS (auto)     : probability average w * P(FB-TS+LR+RA) + (1-w) * P(FBCSP+EA); each component keeps the
                   window/parameters it selected on T in experiments.modern_2a; w in {0, .25, .5, .75, 1}
                   chosen by 5-fold CV on T (out-of-fold probabilities).
  ENS+ (auto)    : the same ensemble but with the FB-TS+ (auto) component.
Writes reports/tables/per_subject_improve.csv
"""
import ast
import os
import sys

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from eegmi.modern.features import band_covs, FB_BANDS
from eegmi.modern.decoders import align_session, fbcsp, ts_lr
from eegmi.modern.evaluate import kappa

SEED = 0
CV = StratifiedKFold(5, shuffle=True, random_state=SEED)
WIN = {'0.5-3.5': [(0.5, 3.5)], '0.5-4.0': [(0.5, 4.0)],
       '0.5-2.5+2.0-4.0': [(0.5, 2.5), (2.0, 4.0)]}
BANDS = {'fb9': [FB_BANDS], 'fb9+mb': [FB_BANDS, ((8, 30),)]}  # band tensors concatenated
EST = ('oas', 'lwf')


def feats(s, sess, win, bands, est):
    """Concatenate band tensors of one or two windows along the band axis, re-centred per session."""
    Cs = []
    for w in WIN[win]:
        C = np.concatenate([band_covs(s, sess, w, b, estimator=est)[0] for b in BANDS[bands]], axis=1)
        y = band_covs(s, sess, w, BANDS[bands][0], estimator=est)[1]
        if est == 'scm':
            tr = np.trace(C, axis1=-2, axis2=-1)[..., None, None]
            C = C + 1e-3 * tr / C.shape[-1] * np.eye(C.shape[-1])
        Cs.append(align_session(C, 'ra'))
    return np.concatenate(Cs, axis=1), y


def oof_proba(model, X, y):
    return cross_val_predict(model, X, y, cv=CV, method='predict_proba')


def run_subject(s, prev):
    rows = []
    # ---- FB-TS+ (auto)
    best = (-1, None)
    for est in EST:
        for win in WIN:
            for bands in BANDS:
                X, y = feats(s, 'T', win, bands, est)
                for C in (0.001, 0.01, 0.1):
                    P = oof_proba(ts_lr(C=C, seed=SEED), X, y)
                    acc = np.mean(P.argmax(1) == y)
                    if acc > best[0] + 1e-12:
                        best = (acc, dict(est=est, win=win, bands=bands, C=C), P)
    cv_acc, cfg, P_fbts_plus_T = best
    XT, yT = feats(s, 'T', cfg['win'], cfg['bands'], cfg['est'])
    XE, yE = feats(s, 'E', cfg['win'], cfg['bands'], cfg['est'])
    m = ts_lr(C=cfg['C'], seed=SEED).fit(XT, yT)
    P_fbts_plus_E = m.predict_proba(XE)
    acc = float(np.mean(P_fbts_plus_E.argmax(1) == yE))
    rows.append(dict(subject=s, method='FB-TS+ (auto)', acc=acc, kappa=kappa(acc), cv_acc_T=cv_acc, choice=str(cfg)))

    # ---- components with the settings they selected on T in modern_2a
    comp = {}
    for name, bands, mode, factory in (('FB-TS+LR+RA', FB_BANDS, 'ra', lambda p: ts_lr(seed=SEED, **p)),
                                       ('FBCSP+EA', FB_BANDS, 'ea', lambda p: fbcsp(seed=SEED, **p))):
        r = prev[(s, name)]
        w = tuple(float(v) for v in r['window'].split('-'))
        p = ast.literal_eval(r['params'])
        CT, yT, _ = band_covs(s, 'T', w, bands); CE, yE, _ = band_covs(s, 'E', w, bands)
        CT, CE = align_session(CT, mode), align_session(CE, mode)
        comp[name] = (oof_proba(factory(p), CT, yT), factory(p).fit(CT, yT).predict_proba(CE))
    comp['FB-TS+ (auto)'] = (P_fbts_plus_T, P_fbts_plus_E)

    for ens, a in (('ENS (auto)', 'FB-TS+LR+RA'), ('ENS+ (auto)', 'FB-TS+ (auto)')):
        PaT, PaE = comp[a]; PbT, PbE = comp['FBCSP+EA']
        scores = [(np.mean((w * PaT + (1 - w) * PbT).argmax(1) == yT), w) for w in (0, .25, .5, .75, 1)]
        cvs, w = max(scores, key=lambda t: (t[0], -abs(t[1] - .5)))  # ties -> closest to equal weights
        acc = float(np.mean((w * PaE + (1 - w) * PbE).argmax(1) == yE))
        rows.append(dict(subject=s, method=ens, acc=acc, kappa=kappa(acc), cv_acc_T=cvs, choice=f'w_FBTS={w}'))
    for r in rows:
        print(r, flush=True)
    return rows


if __name__ == '__main__':
    n_jobs = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    prev = pd.read_csv('reports/tables/per_subject_classical.csv').set_index(['subject', 'method']).to_dict('index')
    rows = [r for o in Parallel(n_jobs=n_jobs)(delayed(run_subject)(s, prev) for s in range(1, 10)) for r in o]
    pd.DataFrame(rows).to_csv('reports/tables/per_subject_improve.csv', index=False)
    print(pd.DataFrame(rows).groupby('method')[['acc', 'kappa']].mean().round(3))
