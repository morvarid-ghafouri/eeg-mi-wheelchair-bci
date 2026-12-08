"""Cross-session alignment.

* Euclidean alignment (EA; He & Wu, IEEE TBME 2020): whiten each session's trials with the
  inverse square root of that session's arithmetic mean covariance.
* Riemannian re-centering (RA; Zanini et al., IEEE TBME 2018): move each session's covariance
  matrices so that their Riemannian (geometric) mean becomes the identity.

Both use only the (unlabelled) trials of a session, never labels. Applied to the evaluation
session they are *unsupervised, transductive* adaptation: the reference matrix is estimated
from all evaluation trials. ``causal=True`` instead estimates it from the trials seen so far
(an online-compatible variant).
"""
import numpy as np
from pyriemann.utils.mean import mean_riemann
from pyriemann.utils.base import invsqrtm


def _covs(X):
    X = X - X.mean(-1, keepdims=True)
    return np.einsum('nct,ndt->ncd', X, X) / X.shape[-1]


def ea_reference(X):
    return invsqrtm(_covs(X).mean(0))


def euclidean_align(X, causal=False, warmup=8):
    X = np.asarray(X, np.float64)
    if not causal:
        R = ea_reference(X)
        return np.einsum('cd,ndt->nct', R, X).astype(np.float32)
    C = _covs(X); out = np.empty_like(X)
    for i in range(len(X)):
        ref = C[:max(i + 1, min(warmup, len(X)))].mean(0)
        out[i] = invsqrtm(ref) @ X[i]
    return out.astype(np.float32)


def recenter(C, causal=False, warmup=8):
    """Riemannian re-centering of SPD matrices C (n, c, c)."""
    if not causal:
        R = invsqrtm(mean_riemann(C))
        return R @ C @ R
    out = np.empty_like(C)
    for i in range(len(C)):
        R = invsqrtm(mean_riemann(C[:max(i + 1, min(warmup, len(C)))]))
        out[i] = R @ C[i] @ R
    return out
