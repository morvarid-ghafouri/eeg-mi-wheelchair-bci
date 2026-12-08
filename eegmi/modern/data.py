"""Loader for BCI Competition IV 2a in the BNCI-Horizon .mat format (dataset 001-2014).

Files: A01T.mat ... A09E.mat from https://bnci-horizon-2020.eu/database/data-sets/001-2014/
(session E labels are included). Point ``BNCI2014_001_DIR`` to the folder (default
``data/bnci2014_001``).

Per trial (Tangermann et al. 2012): fixation cross at t=0 s, cue at t=2 s, motor imagery
until t=6 s, short break of 1.5-2.5 s. Labels 0..3 = left hand, right hand, feet, tongue.
"""
import os
from functools import lru_cache

import numpy as np
import scipy.io as sio
from scipy.signal import butter, sosfiltfilt

FS = 250
CUE = 2.0  # cue onset relative to trial start [s]
N_EEG = 22
CLASSES = ('left hand', 'right hand', 'feet', 'tongue')
DATA_DIR = os.environ.get('BNCI2014_001_DIR', os.path.join('data', 'bnci2014_001'))


@lru_cache(maxsize=4)
def load_runs(subject, session):
    """Return a list of MI runs; each run is a dict(x=(n_samples, 22) float32 [uV],
    onsets=(48,) trial-start sample indices, y=(48,) labels 0..3, artifacts=(48,) bool)."""
    path = os.path.join(DATA_DIR, f'A{subject:02d}{session}.mat')
    data = sio.loadmat(path, squeeze_me=True, struct_as_record=False)['data']
    runs = []
    for r in np.atleast_1d(data):
        if np.size(r.trial) == 0:
            continue  # EOG calibration runs
        x = np.asarray(r.X[:, :N_EEG], dtype=np.float32)
        x[np.isnan(x)] = 0.0
        runs.append(dict(x=x, onsets=np.asarray(r.trial, int) - 1, y=np.asarray(r.y, int) - 1,
                         artifacts=np.asarray(r.artifacts, bool)))
    assert int(r.fs) == FS
    return runs


def bandpass(x, lo, hi, order=4, axis=0):
    sos = butter(order, [lo, hi], btype='band', fs=FS, output='sos')
    return sosfiltfilt(sos, x, axis=axis).astype(np.float32)


def get_epochs(subject, session, tmin=0.5, tmax=2.5, band=(4.0, 40.0), rest=False):
    """Epochs relative to the cue.

    Returns X (n_trials, 22, n_times) float32, y (n_trials,), run index (n_trials,).
    The continuous run is filtered before epoching (no edge effects).
    With ``rest=True`` an extra 'rest' class (label 4) is cut from the fixation period
    before each cue, using the same window length ending ``0.0`` s before the cue
    (requires tmax - tmin <= 2 s).
    """
    n0, n1 = int(round(tmin * FS)), int(round(tmax * FS))
    Xs, ys, gs = [], [], []
    for k, run in enumerate(load_runs(subject, session)):
        xf = bandpass(run['x'], *band) if band else run['x']
        cue = run['onsets'] + int(CUE * FS)
        Xs.append(np.stack([xf[c + n0:c + n1].T for c in cue]))
        ys.append(run['y']); gs.append(np.full(len(cue), k))
        if rest:
            L = n1 - n0
            assert L <= 2 * FS, 'rest window must fit in the 2-s fixation period'
            Xs.append(np.stack([xf[c - L:c].T for c in cue]))
            ys.append(np.full(len(cue), 4)); gs.append(np.full(len(cue), k))
    return np.concatenate(Xs), np.concatenate(ys), np.concatenate(gs)
