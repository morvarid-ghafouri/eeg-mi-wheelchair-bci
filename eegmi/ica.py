"""ICA artefact removal for BCI IV 2a.

FastICA (22 components) is fit on session 1 only, on the 22 EEG channels
high-pass filtered at 1 Hz. A component is treated as ocular and removed if
its absolute correlation with any of the three EOG channels exceeds
THRESH (at most MAX_REMOVE components). The same unmixing is applied to
session 2, so no test information is used.
"""
import numpy as np
from scipy.signal import butter, sosfiltfilt
from sklearn.decomposition import FastICA

import os

from . import core
from .gdf import read_gdf

THRESH = 0.3
MAX_REMOVE = 3


def _eog(sbj, sess):
    x = read_gdf(os.path.join(core.DATA_DIR, f'A0{sbj}{sess}.gdf'))['data'][:, 22:25]
    return np.where(np.isnan(x), 0.0, x)


def clean_subject(sbj, d, return_info=False):
    sos = butter(4, 1 / (core.FS / 2), 'highpass', output='sos')
    xt = sosfiltfilt(sos, d['T']['x'], axis=0)
    eog = sosfiltfilt(sos, _eog(sbj, 'T'), axis=0)
    ica = FastICA(n_components=22, whiten='unit-variance', max_iter=1000,
                  random_state=0)
    ica.fit(xt[::2])                                  # every 2nd sample, for speed
    src = ica.transform(xt)
    corr = np.abs(np.corrcoef(src.T, eog.T)[:22, 22:]).max(axis=1)
    order = np.argsort(corr)[::-1]
    bad = [int(i) for i in order[:MAX_REMOVE] if corr[i] > THRESH]
    for sess in 'TE':
        s = ica.transform(d[sess]['x'])
        s[:, bad] = 0
        d[sess]['x'] = ica.inverse_transform(s)
    if return_info:
        return d, bad, corr
    return d


if __name__ == '__main__':
    for s in range(1, 10):
        _, bad, corr = clean_subject(s, core.load_subject(s), return_info=True)
        print(f'subject {s}: removed {bad}  max |r| with EOG = {np.round(np.sort(corr)[::-1][:4], 2)}')
