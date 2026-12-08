"""Precompute and store per-subject covariances for BCI IV 2a.

For each subject and preprocessing mode, saves (float32):
  tr_cov   bands x trials x ch x ch   sample cov, training window 2.5-4.5 s
  tr_ncov  same, trace-normalised (used to fit CSP)
  tr_scov  same, shrinkage (SVCSP) and trace-normalised
  tr_lam   bands x trials             shrinkage intensities
  te_cov   windows x bands x trials x ch x ch, test session, 2-s window
           starting 2.0 .. 4.0 s in 10-sample steps (51 windows)
  te_cov_fixed bands x trials x ch x ch, test window 2.5-4.5 s
  ytr, yte labels
Usage: python -m eegmi.cache [mode] [workers]   mode = fb | ica_fb
"""
import os
import sys
import numpy as np
from . import core

CACHE_DIR = os.environ.get('EEGMI_CACHE_DIR', 'cache')
TEST_OFFSETS = list(range(0, 501, 10))     # samples after the cue (cue = 2 s)


def path(sbj, mode):
    return os.path.join(CACHE_DIR, f'A0{sbj}_{mode}.npz')


def build(sbj, mode='fb'):
    d = core.load_subject(sbj)
    if mode == 'ica_fb':
        from . import ica
        d = ica.clean_subject(sbj, d)
    out = {'ytr': d['T']['y'], 'yte': d['E']['y']}
    tr_cov, tr_ncov, tr_scov, tr_lam, te_cov, te_fixed = [], [], [], [], [], []
    bands_tr = core.filter_bank(d['T']['x'])
    for b in bands_tr:
        ep = core.epochs(b, d['T']['cue'] + 125, 500)
        tr_cov.append(core.window_covs(ep))
        tr_ncov.append(core._norm_cov(ep))
        sc, lam = core.touloumis_shrinkage(ep, return_lambda=True)
        tr_scov.append(sc)
        tr_lam.append(lam)
    del bands_tr
    for b in core.filter_bank(d['E']['x']):
        seg = core.epochs(b, d['E']['cue'], 1000)
        te_cov.append(np.stack([core.window_covs(seg[:, :, o:o + 500]) for o in TEST_OFFSETS]))
        te_fixed.append(core.window_covs(seg[:, :, 125:625]))
    out.update(tr_cov=np.array(tr_cov, np.float32), tr_ncov=np.array(tr_ncov, np.float32),
               tr_scov=np.array(tr_scov, np.float32), tr_lam=np.array(tr_lam, np.float32),
               te_cov=np.array(te_cov, np.float32).transpose(1, 0, 2, 3, 4),
               te_cov_fixed=np.array(te_fixed, np.float32))
    os.makedirs(CACHE_DIR, exist_ok=True)
    np.savez(path(sbj, mode), **out)
    return sbj


def load(sbj, mode='fb'):
    z = np.load(path(sbj, mode))
    out = {}
    for k in z.files:
        a = z[k]
        # the large sliding-window array stays float32 to save memory
        out[k] = a.astype(float) if (a.dtype == np.float32 and k != 'te_cov') else a
    return out


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'fb'
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    from concurrent.futures import ProcessPoolExecutor
    todo = [s for s in range(1, 10) if not os.path.exists(path(s, mode))]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for s in ex.map(build, todo, [mode] * len(todo)):
            print('cached subject', s, mode, flush=True)
