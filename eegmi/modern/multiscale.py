"""Run-aware multiscale fusion (MSF), v0.4.

Port of M. Ghafouri's Dec-2026 Python pipeline (``step8_multiscale.py``), adapted to this package:

* views     = (band, window) pairs; default 8 bands (6 narrow + 2 wide) x 3 cue-relative windows
* experts   = per view, (a) tangent-space ridge classifier around the training reference and
              (b) one-versus-one CSP (m = 2) + shrinkage LDA  ->  2 experts per view
* stacking  = class scores of every expert are produced out-of-fold by leaving one acquisition run
              (or one chronological block) of the TRAINING data out; non-negative least squares on
              those scores, with an extra ridge penalty proportional to the run-to-run instability of
              each expert's squared error (her rule), gives the expert weights
* test      = experts refitted on all training data, weighted sum of centred scores, arg-max

Nothing is selected on test data. Optional Riemannian re-centering (``align='ra'``) of each session
before fitting is the v0.4 addition (MSF+RA).
"""
import numpy as np
from scipy.linalg import eigh
from scipy.optimize import nnls
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

MS_BANDS = ((4, 8), (8, 12), (12, 16), (16, 20), (20, 28), (28, 36), (8, 16), (16, 32))
MS_WINDOWS = ((0.5, 2.5), (0.2, 1.7), (1.4, 3.4))   # seconds after the cue


def _logm_whitened(C, W):
    v, U = np.linalg.eigh(W @ C @ W)
    return (U * np.log(np.maximum(v, 1e-6))[..., None, :]) @ np.swapaxes(U, -1, -2)


def tangent_features(train, query):
    """Upper-triangular log-map features around the arithmetic mean of the training covariances."""
    ref = train.mean(0)
    e, V = np.linalg.eigh(ref)
    W = (V / np.sqrt(np.maximum(e, max(e[-1] * 1e-8, np.finfo(float).tiny)))) @ V.T
    r, c = np.triu_indices(len(e))
    w = np.where(r == c, 1.0, np.sqrt(2.0))
    return _logm_whitened(train, W)[:, r, c] * w, _logm_whitened(query, W)[:, r, c] * w


def tangent_ridge_scores(train, y, query, classes):
    """Kernel-form ridge regression on one-hot targets (ridge = mean kernel diagonal)."""
    F, Fq = tangent_features(train, query)
    mu = F.mean(0)
    F = F - mu
    K = F @ F.T
    K.flat[::len(F) + 1] += max(np.trace(K) / len(F), 1e-8)
    T = (y[:, None] == classes).astype(float)
    prior = T.mean(0)
    return (Fq - mu) @ (F.T @ np.linalg.solve(K, T - prior)) + prior


def _csp_pair(Ca, Cb, m=2):
    A, B = Ca.mean(0), Cb.mean(0)
    v, U = eigh(A, A + B)
    idx = np.r_[np.arange(m), np.arange(len(v) - m, len(v))]
    return U[:, idx]


def _logvar(C, Ws):
    out = []
    for W in Ws:
        v = np.einsum('cf,ncd,df->nf', W, C, W)
        out.append(np.log(v / v.sum(1, keepdims=True)))
    return np.hstack(out)


def csp_lda_scores(train, y, query, classes, m=2):
    """One-versus-one CSP on trace-normalised covariances + shrinkage LDA; probabilities over ``classes``."""
    tn = train / np.trace(train, axis1=1, axis2=2)[:, None, None]
    present = [k for k in classes if np.any(y == k)]
    Ws = [_csp_pair(tn[y == a], tn[y == b], m) for i, a in enumerate(present) for b in present[i + 1:]]
    model = make_pipeline(StandardScaler(), LinearDiscriminantAnalysis(solver='lsqr', shrinkage='auto'))
    model.fit(_logvar(train, Ws), y)
    P = np.zeros((len(query), len(classes)))
    P[:, np.searchsorted(classes, model.classes_)] = model.predict_proba(_logvar(query, Ws))
    return P


def expert_scores(views_train, y, views_query, classes):
    """views_*: (n_views, n, c, c). Returns centred scores (2 * n_views, n_query, K)."""
    S = []
    for Ct, Cq in zip(views_train, views_query):
        S.append(tangent_ridge_scores(Ct, y, Cq, classes))
        S.append(csp_lda_scores(Ct, y, Cq, classes))
    S = np.asarray(S)
    return S - S.mean(-1, keepdims=True)


def cross_fit(views, y, groups, classes):
    """Out-of-fold expert scores, leaving one group (run / chronological block) out at a time."""
    oof = np.zeros((2 * len(views), len(y), len(classes)))
    for g in np.unique(groups):
        h = groups == g
        oof[:, h] = expert_scores(views[:, ~h], y[~h], views[:, h], classes)
    return oof


def nnls_weights(scores, y, groups, classes, base=0.002):
    """Non-negative stacking weights; penalty grows with the expert's run-to-run loss instability."""
    K = len(classes)
    T = (y[:, None] == classes).astype(float) - 1.0 / K
    D = scores.reshape(len(scores), -1).T
    loss = np.stack([np.mean((scores[:, groups == g] - T[groups == g]) ** 2, axis=(1, 2))
                     for g in np.unique(groups)])
    pen = len(D) * (base + loss.std(0))
    w = nnls(np.vstack([D, np.diag(np.sqrt(pen))]), np.r_[T.ravel(), np.zeros(len(scores))])[0]
    return w if np.any(w) else np.ones(len(scores))


class MultiscaleFusion:
    """Fit on training views (n_views, n, c, c) with labels and run/block groups; score test views."""

    def __init__(self, classes, mask=None, weighted=True):
        self.classes, self.mask, self.weighted = np.asarray(classes), mask, weighted

    def fit(self, views, y, groups):
        self.views_, self.y_ = views, y
        oof = cross_fit(views, y, groups, self.classes)
        self.oof_ = oof
        sel = self._sel(len(oof))
        self.w_ = (nnls_weights(oof[sel], y, groups, self.classes) if self.weighted
                   else np.ones(sel.sum()))
        return self

    def _sel(self, n):
        return np.ones(n, bool) if self.mask is None else np.asarray(self.mask, bool)

    def decision_function(self, views_query):
        S = expert_scores(self.views_, self.y_, views_query, self.classes)
        return np.einsum('e,enk->nk', self.w_, S[self._sel(len(S))])

    def predict(self, views_query):
        return self.classes[self.decision_function(views_query).argmax(1)]


def expert_mask(n_views, kind='all', n_windows=3, first_window_only=False):
    """Masks over the 2*n_views experts (ordered view-major: tangent, csp)."""
    tangent = np.tile([True, False], n_views)
    first = np.repeat(np.tile(np.arange(n_windows) == 0, n_views // n_windows), 2)
    m = tangent if kind == 'tangent' else np.ones(2 * n_views, bool)
    return m & first if first_window_only else m
