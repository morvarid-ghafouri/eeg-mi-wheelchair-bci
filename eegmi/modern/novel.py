"""v0.3 methods.

* ``identity_ts``  tangent-space features at the identity of per-block re-centred covariances. After
                   Riemannian re-centering every subject/session has its mean at the identity, so all
                   subjects share one tangent space and a single classifier can be trained on many people.
* ``CrossSubjectTS`` cross-subject filter-bank tangent-space model trained only on OTHER subjects
                   (each subject's blocks re-centred separately); used as an extra ensemble member.
* ``crop_offsets`` / ``average_crops``  sliding-crop training augmentation and crop-averaged inference
                   (inspired by the thesis' online code, which shifted 2-s windows in 100-ms steps).
* ``simplex_weights`` grid of ensemble weights (choose on training data only).
"""
import itertools

import numpy as np
from pyriemann.utils.base import logm
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def identity_ts(C):
    """C (n, b, c, c) re-centred SPD -> (n, b * c(c+1)/2) upper-triangular log-map at identity."""
    n, b, c, _ = C.shape
    iu = np.triu_indices(c)
    w = np.where(iu[0] == iu[1], 1.0, np.sqrt(2.0))
    L = logm(C.reshape(-1, c, c)).reshape(n, b, c, c)
    return (L[:, :, iu[0], iu[1]] * w).reshape(n, -1)


class CrossSubjectTS:
    def __init__(self, C=0.01, seed=0):
        self.C, self.seed = C, seed

    def fit(self, F, y):
        self.model_ = make_pipeline(StandardScaler(), LogisticRegression(C=self.C, max_iter=3000,
                                                                         random_state=self.seed)).fit(F, y)
        self.classes_ = self.model_.classes_
        return self

    def predict_proba(self, F):
        return self.model_.predict_proba(F)


def crop_offsets(win_len, last_end, start=0.5, step=0.25):
    """Offsets of crops of length ``win_len`` starting at ``start`` until ``last_end`` seconds."""
    n = int(np.floor((last_end - start - win_len) / step + 1e-9)) + 1
    return [round(i * step, 3) for i in range(max(n, 1))]


def average_crops(P, tid):
    """Average crop probabilities P (n_crops_total, K) per trial id -> (n_trials, K) in tid order."""
    u = np.unique(tid)
    return np.stack([P[tid == t].mean(0) for t in u]), u


def simplex_weights(k, step=0.25):
    g = np.arange(0, 1 + 1e-9, step)
    return [w for w in itertools.product(g, repeat=k) if abs(sum(w) - 1) < 1e-9]
