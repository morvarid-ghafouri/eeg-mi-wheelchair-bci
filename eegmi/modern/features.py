"""Band-limited trial covariance matrices with an on-disk cache.

All classical and Riemannian decoders in this package work on covariance tensors
``C`` of shape (n_trials, n_bands, n_channels, n_channels), so the expensive filtering is
done once per subject, session, window and band set.
"""
import hashlib
import json
import os

import numpy as np
from pyriemann.estimation import Covariances

from .data import load_runs, bandpass, FS, CUE

FB_BANDS = tuple((f, f + 4) for f in range(4, 40, 4))  # nine 4-Hz bands, 4-40 Hz (Ang et al. 2012)
MU_BETA = ((8, 30),)
WINDOWS = ((0.5, 2.5), (0.5, 3.5), (0.5, 4.0))          # seconds after the cue
CACHE_DIR = os.environ.get('EEGMI_CACHE_DIR', 'cache')


def _key(**kw):
    return hashlib.md5(json.dumps(kw, sort_keys=True).encode()).hexdigest()[:12]


def band_covs(subject, session, window, bands, estimator='oas', rest=False):
    """Return (C, y, run) with C (n, n_bands, 22, 22) float64.

    ``rest=True`` appends one 'rest' epoch (label 4) per trial: the window of the same length
    that ends at the cue, i.e. the fixation-cross period (requires a window of <= 2 s)."""
    os.makedirs(CACHE_DIR, exist_ok=True)
    f = os.path.join(CACHE_DIR, f'cov_A{subject:02d}{session}_{_key(w=window, b=bands, e=estimator, **({'r': True} if rest else {}))}.npz')
    if os.path.exists(f):
        z = np.load(f)
        return z['C'], z['y'], z['run']
    n0, n1 = int(round(window[0] * FS)), int(round(window[1] * FS))
    runs = load_runs(subject, session)
    L = n1 - n0
    assert not rest or L <= 2 * FS
    y = np.concatenate([np.r_[r['y'], np.full(len(r['y']), 4)] if rest else r['y'] for r in runs])
    run = np.concatenate([np.full(len(r['y']) * (2 if rest else 1), k) for k, r in enumerate(runs)])
    C = np.empty((len(y), len(bands), 22, 22))
    est = Covariances(estimator)
    for b, (lo, hi) in enumerate(bands):
        eps = []
        for r in runs:
            xf = bandpass(r['x'], lo, hi)
            cue = r['onsets'] + int(CUE * FS)
            eps.append(np.stack([xf[c + n0:c + n1].T for c in cue]).astype(np.float64))
            if rest:
                eps.append(np.stack([xf[c - L:c].T for c in cue]).astype(np.float64))
        C[:, b] = est.fit_transform(np.concatenate(eps))
    np.savez_compressed(f, C=C, y=y, run=run)
    return C, y, run
