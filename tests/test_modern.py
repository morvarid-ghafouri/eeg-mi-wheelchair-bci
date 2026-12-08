"""Synthetic smoke tests for eegmi.modern (no data needed)."""
import numpy as np
import pytest

pyriemann = pytest.importorskip('pyriemann')

from eegmi.modern.align import euclidean_align, recenter            # noqa: E402
from eegmi.modern.decoders import align_session, fbcsp, mdm, ts_lr  # noqa: E402
from eegmi.modern.evaluate import kappa                             # noqa: E402


def _toy(n=80, c=6, t=200, seed=0):
    rng = np.random.default_rng(seed)
    y = np.repeat(np.arange(4), n // 4)
    X = rng.standard_normal((n, c, t))
    for k in range(4):
        X[y == k, k] *= 3.0          # class k has a high-variance channel k
    return X, y


def _covs(X):
    C = np.einsum('nct,ndt->ncd', X, X) / X.shape[-1]
    return C[:, None]                 # one band


def test_kappa():
    assert kappa(0.25) == 0 and kappa(1.0) == 1


def test_alignment_whitens():
    X, _ = _toy()
    Xa = euclidean_align(X * 5)
    C = np.einsum('nct,ndt->ncd', Xa, Xa).mean(0) / X.shape[-1]
    assert np.allclose(C, np.eye(C.shape[0]), atol=0.15)
    R = recenter(_covs(X)[:, 0])
    assert R.shape == (80, 6, 6)


@pytest.mark.parametrize('make', [lambda: fbcsp(k=8), mdm, lambda: ts_lr(1.0)])
def test_decoders_learn(make):
    X, y = _toy()
    Xe, ye = _toy(seed=1)
    C, Ce = align_session(_covs(X), 'ra'), align_session(_covs(Xe), 'ra')
    acc = np.mean(make().fit(C, y).predict(Ce) == ye)
    assert acc > 0.7
