"""v0.3 methods on BCI IV 2a, strict T -> E (everything chosen on T; other subjects' session T only).

    python -m experiments.improve_v3_2a [n_jobs]

  XS-TS   cross-subject filter-bank tangent space trained on the session-T data of the 8 OTHER
          subjects (per-session re-centering, tangent space at the identity, C = 0.01 fixed a priori)
  CROP    FB-TS+LR+RA on 2-s crops shifted by 0.25 s within 0.5-4.0 s; crop-averaged inference
  ENS+XS, ENS-v3   convex combinations (0.25 grid) chosen on out-of-fold probabilities on T
Writes reports/tables/per_subject_v3_2a.csv
"""
import ast
import sys

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold, cross_val_predict

from eegmi.modern.decoders import align_session, fbcsp, ts_lr
from eegmi.modern.evaluate import kappa
from eegmi.modern.features import FB_BANDS, band_covs
from eegmi.modern.novel import CrossSubjectTS, average_crops, crop_offsets, identity_ts, simplex_weights

SEED = 0
CV = StratifiedKFold(5, shuffle=True, random_state=SEED)
OFFS = crop_offsets(2.0, 4.0)


def xs_feats(s):
    out = []
    for sess in 'TE':
        C, y, _ = band_covs(s, sess, (0.5, 2.5), FB_BANDS)
        out += [identity_ts(align_session(C, 'ra')), y]
    return out


def crop_covs(s, sess):
    Cs = [band_covs(s, sess, (0.5 + o, 2.5 + o), FB_BANDS) for o in OFFS]
    n = len(Cs[0][1])
    C = np.stack([c[0] for c in Cs], 1).reshape(n * len(OFFS), len(FB_BANDS), 22, 22)  # trial-major
    y = np.repeat(Cs[0][1], len(OFFS)); tid = np.repeat(np.arange(n), len(OFFS))
    return align_session(C, 'ra'), y, tid


def run_subject(s, prev, xs):
    comp = {}
    for name, mode, factory in (('FB-TS+LR+RA', 'ra', lambda p: ts_lr(seed=SEED, **p)),
                                ('FBCSP+EA', 'ea', lambda p: fbcsp(seed=SEED, **p))):
        r = prev[(s, name)]
        w = tuple(float(v) for v in r['window'].split('-'))
        p = ast.literal_eval(r['params'])
        CT, yT, _ = band_covs(s, 'T', w, FB_BANDS); CE, yE, _ = band_covs(s, 'E', w, FB_BANDS)
        CT, CE = align_session(CT, mode), align_session(CE, mode)
        comp[name] = (cross_val_predict(factory(p), CT, yT, cv=CV, method='predict_proba'),
                      factory(p).fit(CT, yT).predict_proba(CE))
    comp['XS-TS'] = xs
    CT, yTc, tT = crop_covs(s, 'T'); CE, _, tE = crop_covs(s, 'E')
    cv = StratifiedGroupKFold(5, shuffle=True, random_state=SEED)
    best = (-1, None, None)
    for c in (0.001, 0.01, 0.1):
        P, _ = average_crops(cross_val_predict(ts_lr(C=c, seed=SEED), CT, yTc, cv=cv, groups=tT,
                                               method='predict_proba'), tT)
        acc = np.mean(P.argmax(1) == yT)
        if acc > best[0] + 1e-12:
            best = (acc, c, P)
    comp['CROP'] = (best[2], average_crops(ts_lr(C=best[1], seed=SEED).fit(CT, yTc).predict_proba(CE), tE)[0])
    rows = []
    for name in ('XS-TS', 'CROP'):
        acc = float(np.mean(comp[name][1].argmax(1) == yE))
        rows.append(dict(subject=s, method=name, acc=acc, kappa=kappa(acc),
                         cv_acc_T=float(np.mean(comp[name][0].argmax(1) == yT)),
                         choice=f'C={best[1]}' if name == 'CROP' else 'C=0.01'))
    for ens, comps in (('ENS+XS', ('FB-TS+LR+RA', 'FBCSP+EA', 'XS-TS')),
                       ('ENS-v3', ('FB-TS+LR+RA', 'FBCSP+EA', 'XS-TS', 'CROP'))):
        bw = (-1, None)
        for w in simplex_weights(len(comps)):
            a = np.mean(sum(wi * comp[c][0] for wi, c in zip(w, comps)).argmax(1) == yT)
            if a > bw[0] + 1e-12 or (abs(a - bw[0]) < 1e-12 and np.std(w) < np.std(bw[1])):
                bw = (a, w)
        acc = float(np.mean(sum(wi * comp[c][1] for wi, c in zip(bw[1], comps)).argmax(1) == yE))
        rows.append(dict(subject=s, method=ens, acc=acc, kappa=kappa(acc), cv_acc_T=bw[0],
                         choice=str(dict(zip(comps, bw[1])))))
    print(rows, flush=True)
    return rows


if __name__ == '__main__':
    n_jobs = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    prev = pd.read_csv('reports/tables/per_subject_classical.csv').set_index(['subject', 'method']).to_dict('index')
    F = dict(zip(range(1, 10), Parallel(n_jobs=n_jobs)(delayed(xs_feats)(s) for s in range(1, 10))))
    xs = {}
    for s in range(1, 10):
        o = [t for t in range(1, 10) if t != s]
        m = CrossSubjectTS(C=0.01, seed=SEED).fit(np.concatenate([F[t][0] for t in o]),
                                                  np.concatenate([F[t][1] for t in o]))
        xs[s] = (m.predict_proba(F[s][0]), m.predict_proba(F[s][2]))
    rows = [r for o in Parallel(n_jobs=n_jobs)(delayed(run_subject)(s, prev, xs[s]) for s in range(1, 10)) for r in o]
    pd.DataFrame(rows).to_csv('reports/tables/per_subject_v3_2a.csv', index=False)
    print(pd.DataFrame(rows).groupby('method')[['acc', 'kappa']].mean().round(3))
