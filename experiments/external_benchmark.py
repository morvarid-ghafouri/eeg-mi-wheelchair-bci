"""v0.3 benchmark on external public MI datasets (chronological train -> test split, everything
selected by cross-validation on the training part only).

    python -m experiments.external_benchmark weibo [n_jobs] [classes]
    python -m experiments.external_benchmark physionet [n_jobs] [classes]
``classes`` default '012' (left hand, right hand, feet); '0123' adds rest.

Methods
  baselines     FBCSP, FBCSP+EA, MDM(+RA), TS+LR(+RA), FB-TS+LR(+RA)   (as in v0.2)
  MATLAB ports  FBCSP-DS   FBCSP on diagonal-target shrinkage covariances (thesis' shrinkage CSP)
                FBCSP-FDR  Fisher-ratio feature ranking instead of mutual information
                FBCSP-vote majority vote of shrinkage LDA, 5-NN and nearest centroid
  new (v0.3)    XS-TS      cross-subject filter-bank tangent space, trained on OTHER subjects only
                           (per-block re-centering; tangent space at the identity; C = 0.01 fixed a priori;
                            Weibo: leave-one-subject-out, PhysioNet: 5 subject groups)
                CROP       FB-TS+LR+RA trained on 2-s crops shifted by 0.25 s (0.5-4.0 s after the cue),
                           crop-averaged probabilities at test time; CV grouped by trial
                ENS        w*FB-TS+LR+RA + (1-w)*FBCSP+EA                      (v0.2)
                ENS+XS     convex combination of FB-TS+LR+RA, FBCSP+EA, XS-TS
                ENS-v3     convex combination of FB-TS+LR+RA, FBCSP+EA, XS-TS, CROP
                ensemble weights on a 0.25 grid, chosen on out-of-fold probabilities of the training part
Writes reports/tables/external/<dataset>[_rest]_per_subject.csv
"""
import os
import sys
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold, cross_val_predict

from eegmi.modern.decoders import align_session, fbcsp, mdm, ts_lr
from eegmi.modern.external import SUBJECTS, band_covs
from eegmi.modern.features import FB_BANDS, MU_BETA
from eegmi.modern.novel import CrossSubjectTS, average_crops, crop_offsets, identity_ts, simplex_weights
from eegmi.modern.ported import fbcsp_fdr, fbcsp_vote

SEED = 0
WINDOWS = ((0.5, 2.5), (0.5, 3.5))
CV = StratifiedKFold(5, shuffle=True, random_state=SEED)
METHODS = {  # name: (bands, estimator, align, factory, grid)
    'FBCSP':       (FB_BANDS, 'oas', None, lambda **p: fbcsp(seed=SEED, **p), [dict(k=k) for k in (8, 16, 32)]),
    'FBCSP+EA':    (FB_BANDS, 'oas', 'ea', lambda **p: fbcsp(seed=SEED, **p), [dict(k=k) for k in (8, 16, 32)]),
    'MDM':         (MU_BETA, 'oas', None, lambda **p: mdm(), [dict()]),
    'MDM+RA':      (MU_BETA, 'oas', 'ra', lambda **p: mdm(), [dict()]),
    'TS+LR':       (MU_BETA, 'oas', None, lambda **p: ts_lr(seed=SEED, **p), [dict(C=c) for c in (0.01, 0.1, 1.0)]),
    'TS+LR+RA':    (MU_BETA, 'oas', 'ra', lambda **p: ts_lr(seed=SEED, **p), [dict(C=c) for c in (0.01, 0.1, 1.0)]),
    'FB-TS+LR':    (FB_BANDS, 'oas', None, lambda **p: ts_lr(seed=SEED, **p), [dict(C=c) for c in (0.001, 0.01, 0.1)]),
    'FB-TS+LR+RA': (FB_BANDS, 'oas', 'ra', lambda **p: ts_lr(seed=SEED, **p), [dict(C=c) for c in (0.001, 0.01, 0.1)]),
    'FBCSP-DS':    (FB_BANDS, 'sdiag', None, lambda **p: fbcsp(seed=SEED, **p), [dict(k=k) for k in (8, 16, 32)]),
    'FBCSP-FDR':   (FB_BANDS, 'oas', None, lambda **p: fbcsp_fdr(**p), [dict(k=k) for k in (8, 16, 32)]),
    'FBCSP-vote':  (FB_BANDS, 'oas', None, lambda **p: fbcsp_vote(seed=SEED, **p), [dict(k=k) for k in (8, 16, 32)]),
}
XS_WINDOW = (0.5, 2.5)


def kappa(acc, K):
    return (acc - 1 / K) / (1 - 1 / K)


def blocks(C, tr, mode):
    """Align the training and the test block separately (unsupervised)."""
    return align_session(C[tr], mode), align_session(C[~tr], mode)


def fit_select(ds, s, cls, bands, est, mode, factory, grid):
    best = (-1, None, None, None)
    for w in WINDOWS:
        C, y, tr, _ = band_covs(ds, s, w, bands, est, cls)
        CT, _ = blocks(C, tr, mode)
        for p in grid:
            P = cross_val_predict(factory(**p), CT, y[tr], cv=CV, method='predict_proba')
            acc = np.mean(P.argmax(1) == np.searchsorted(np.unique(y), y[tr]))
            if acc > best[0] + 1e-12:
                best = (acc, w, p, P)
    acc_cv, w, p, P_oof = best
    C, y, tr, _ = band_covs(ds, s, w, bands, est, cls)
    CT, CE = blocks(C, tr, mode)
    m = factory(**p).fit(CT, y[tr])
    return dict(cv=acc_cv, window=w, params=p, P_oof=P_oof, P_test=m.predict_proba(CE), yT=y[tr], yE=y[~tr])


def xs_features(ds, s, cls):
    C, y, tr, _ = band_covs(ds, s, XS_WINDOW, FB_BANDS, 'oas', cls)
    CT, CE = blocks(C, tr, 'ra')
    return identity_ts(CT), y[tr], identity_ts(CE), y[~tr]


def crop_model(ds, s, cls):
    offs = crop_offsets(2.0, 4.0)
    C, y, tr, tid = band_covs(ds, s, (0.5, 2.5), FB_BANDS, 'oas', cls, crops=offs)
    CT, CE = blocks(C, tr, 'ra')
    yT, tT, tE = y[tr], tid[tr], tid[~tr]
    cv = StratifiedGroupKFold(5, shuffle=True, random_state=SEED)
    best = (-1, None, None)
    for c in (0.001, 0.01, 0.1):
        P = cross_val_predict(ts_lr(C=c, seed=SEED), CT, yT, cv=cv, groups=tT, method='predict_proba')
        Pt, u = average_crops(P, tT)
        ytr = np.array([yT[tT == t][0] for t in u])
        acc = np.mean(Pt.argmax(1) == np.searchsorted(np.unique(y), ytr))
        if acc > best[0] + 1e-12:
            best = (acc, c, Pt)
    m = ts_lr(C=best[1], seed=SEED).fit(CT, yT)
    PE, _ = average_crops(m.predict_proba(CE), tE)
    return dict(cv=best[0], window=(0.5, 4.0), params=dict(C=best[1], crops=len(offs)), P_oof=best[2], P_test=PE)


def run_subject(ds, s, cls, xs):
    t0 = time.time()
    res = {name: fit_select(ds, s, cls, *cfg) for name, cfg in METHODS.items()}
    yT, yE = res['FBCSP']['yT'], res['FBCSP']['yE']
    res['XS-TS'] = dict(cv=np.mean(xs[0].argmax(1) == np.searchsorted(cls, yT)), window=XS_WINDOW,
                        params=dict(C=0.01), P_oof=xs[0], P_test=xs[1])
    res['CROP'] = crop_model(ds, s, cls)
    yTi = np.searchsorted(cls, yT)
    for ens, comps in (('ENS', ('FB-TS+LR+RA', 'FBCSP+EA')),
                       ('ENS+XS', ('FB-TS+LR+RA', 'FBCSP+EA', 'XS-TS')),
                       ('ENS-v3', ('FB-TS+LR+RA', 'FBCSP+EA', 'XS-TS', 'CROP'))):
        best = (-1, None)
        for w in simplex_weights(len(comps)):
            acc = np.mean(sum(wi * res[c]['P_oof'] for wi, c in zip(w, comps)).argmax(1) == yTi)
            # ties -> the most even weighting
            if acc > best[0] + 1e-12 or (abs(acc - best[0]) < 1e-12 and np.std(w) < np.std(best[1])):
                best = (acc, w)
        res[ens] = dict(cv=best[0], window=None, params=dict(zip(comps, best[1])),
                        P_test=sum(wi * res[c]['P_test'] for wi, c in zip(best[1], comps)))
    rows = []
    yEi = np.searchsorted(cls, yE)
    for name, r in res.items():
        acc = float(np.mean(r['P_test'].argmax(1) == yEi))
        rows.append(dict(dataset=ds, subject=s, method=name, acc=acc, kappa=kappa(acc, len(cls)), cv_acc=r['cv'],
                         window=None if r['window'] is None else f"{r['window'][0]}-{r['window'][1]}",
                         params=str(r['params']), n_train=len(yT), n_test=len(yE)))
    print(f'{ds} S{s:03d} done in {time.time() - t0:.0f}s: ' +
          ' '.join(f"{r['method']}={r['acc']:.2f}" for r in rows), flush=True)
    return rows


def cross_subject(ds, subs, cls, n_jobs):
    feats = dict(zip(subs, Parallel(n_jobs=n_jobs)(delayed(xs_features)(ds, s, cls) for s in subs)))
    groups = [[s] for s in subs] if len(subs) <= 20 else [list(g) for g in np.array_split(np.array(subs), 5)]
    out = {}
    for g in groups:
        others = [s for s in subs if s not in g]
        F = np.concatenate([np.concatenate([feats[o][0], feats[o][2]]) for o in others])
        y = np.concatenate([np.concatenate([feats[o][1], feats[o][3]]) for o in others])
        m = CrossSubjectTS(C=0.01, seed=SEED).fit(F, y)
        for s in g:
            out[s] = (m.predict_proba(feats[s][0]), m.predict_proba(feats[s][2]))
        print(f'{ds} XS group {g[0]}..{g[-1]}: trained on {len(y)} trials of {len(others)} subjects', flush=True)
    return out


if __name__ == '__main__':
    ds = sys.argv[1]
    n_jobs = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    cls = tuple(int(c) for c in (sys.argv[3] if len(sys.argv) > 3 else '012'))
    subs = SUBJECTS[ds]
    if os.environ.get('EEGMI_MAX_SUBJECTS'):
        subs = subs[:int(os.environ['EEGMI_MAX_SUBJECTS'])]
    xs = cross_subject(ds, subs, cls, n_jobs)
    rows = [r for o in Parallel(n_jobs=n_jobs)(delayed(run_subject)(ds, s, cls, xs[s]) for s in subs) for r in o]
    os.makedirs('reports/tables/external', exist_ok=True)
    tag = ds + ('' if cls == (0, 1, 2) else '_' + ''.join(map(str, cls)))
    pd.DataFrame(rows).to_csv(f'reports/tables/external/{tag}_per_subject.csv', index=False)
    print(pd.DataFrame(rows).groupby('method')[['acc', 'kappa']].mean().sort_values('kappa', ascending=False).round(3))
