"""v0.4: run-aware multiscale fusion (port of the Dec-2026 pipeline) on 2a, Weibo 2014 and PhysioNet.

    python -m experiments.multiscale_v4 <2a|weibo|physionet|iiia> [n_jobs]

Training part only for every choice: expert weights are learned from leave-one-run-out scores on
session T (2a: the six runs) or, for the single-session external datasets, from four chronological
blocks of the training part. Variants
  MSF-TS-1W     tangent experts, first window (0.5-2.5 s) only, equal weights
  MSF-TS-EQ     tangent experts, three windows, equal weights
  MSF-TS        tangent experts, three windows, learned weights
  MSF           tangent + CSP experts, learned weights            (her best configuration)
  MSF+RA        as MSF, each session / block re-centred (Riemannian) before fitting   (v0.4)
Writes reports/tables/v4/msf_<dataset>.csv
"""
import os
import sys

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from eegmi.modern.decoders import align_session
from eegmi.modern.evaluate import kappa
from eegmi.modern.multiscale import MS_BANDS, MS_WINDOWS, MultiscaleFusion, expert_mask

N_VIEWS = len(MS_BANDS) * len(MS_WINDOWS)


def _views(Cs):
    """list over windows of (n, n_bands, c, c) -> (n_views, n, c, c), band-major / window-minor."""
    V = np.stack(Cs, 0)                       # (W, n, B, c, c)
    return V.transpose(2, 0, 1, 3, 4).reshape(N_VIEWS, V.shape[1], *V.shape[-2:])


def _align(V):
    return np.stack([align_session(v[:, None], 'ra')[:, 0] for v in V])


def load(ds, s):
    if ds == '2a':
        from eegmi.modern.features import band_covs
        out = {}
        for sess in 'TE':
            Cs, y, run = [], None, None
            for w in MS_WINDOWS:
                C, y, run = band_covs(s, sess, w, MS_BANDS)
                Cs.append(C)
            out[sess] = (_views(Cs), y, run)
        return out['T'], out['E'], np.arange(4)
    from eegmi.modern.external import band_covs
    cls = (0, 1, 2, 3) if ds == 'iiia' else (0, 1, 2)
    Cs = []
    for w in MS_WINDOWS:
        C, y, tr, tid = band_covs(ds, s, w, MS_BANDS, classes=cls)
        Cs.append(C)
    V = _views(Cs)
    itr, ite = np.flatnonzero(tr), np.flatnonzero(~tr)
    groups = np.zeros(len(itr), int)
    for g, blk in enumerate(np.array_split(np.arange(len(itr)), 4)):   # chronological blocks
        groups[blk] = g
    return (V[:, itr], y[itr], groups), (V[:, ite], y[ite], None), np.arange(len(cls))


def run(ds, s):
    (VT, yT, gT), (VE, yE, _), classes = load(ds, s)
    K = len(classes)
    rows = []
    variants = [('MSF-TS-1W', expert_mask(N_VIEWS, 'tangent', first_window_only=True), False, False),
                ('MSF-TS-EQ', expert_mask(N_VIEWS, 'tangent'), False, False),
                ('MSF-TS', expert_mask(N_VIEWS, 'tangent'), True, False),
                ('MSF', expert_mask(N_VIEWS, 'all'), True, False),
                ('MSF+RA', expert_mask(N_VIEWS, 'all'), True, True)]
    cache = {}
    for name, mask, weighted, ra in variants:
        if ra not in cache:
            A, B = (_align(VT), _align(VE)) if ra else (VT, VE)
            m = MultiscaleFusion(classes, mask=None, weighted=False).fit(A, yT, gT)
            cache[ra] = (m, B)
        m, B = cache[ra]
        m.mask, m.weighted = mask, weighted
        from eegmi.modern.multiscale import nnls_weights
        m.w_ = nnls_weights(m.oof_[mask], yT, gT, classes) if weighted else np.ones(mask.sum())
        acc = float(np.mean(m.predict(B) == yE))
        rows.append(dict(dataset=ds, subject=s, method=name, acc=acc, kappa=kappa(acc, K),
                         n_experts_used=int(np.sum(m.w_ > 1e-9))))
    print(rows[-2:], flush=True)
    return rows


if __name__ == '__main__':
    ds = sys.argv[1]
    n_jobs = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    if ds == '2a':
        subs = list(range(1, 10))
    else:
        from eegmi.modern.external import SUBJECTS
        subs = SUBJECTS[ds][:int(os.environ.get('EEGMI_MAX_SUBJECTS', 10 ** 6))]
    rows = [r for o in Parallel(n_jobs=n_jobs)(delayed(run)(ds, s) for s in subs) for r in o]
    os.makedirs('reports/tables/v4', exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(f'reports/tables/v4/msf_{ds}.csv', index=False)
    print(df.groupby('method')[['acc', 'kappa']].mean().round(3))
