"""Smoke tests on synthetic data (no dataset needed): python -m pytest -q"""
import numpy as np

from eegmi import core


def _toy(n=40, ch=6, s=500, seed=0):
    rng = np.random.default_rng(seed)
    y = np.repeat([1, 2, 3, 4], n // 4)
    ep = rng.standard_normal((n, ch, s))
    for k in range(4):                     # class k has extra variance on channel k
        ep[y == k + 1, k] *= 3.0
    return ep, y


def test_csp_features_separate_classes():
    ep, y = _toy()
    covs = core._norm_cov(ep)
    ws = core.fit_csp(covs, y, 1, 'ovo')
    X = core.csp_features(ep, ws)
    assert X.shape == (len(y), 6 * 2)
    assert np.isfinite(X).all()
    # the covariance-based feature path must agree with the time-domain path
    X2 = core.features_from_covs(core.window_covs(ep), ws)
    assert np.allclose(X, X2, atol=1e-6)


def test_shrinkage_is_valid_covariance():
    ep, _ = _toy(n=8)
    covs, lam = core.touloumis_shrinkage(ep, return_lambda=True)
    assert covs.shape == (8, 6, 6)
    assert ((lam >= 0) & (lam <= 1)).all()
    assert np.allclose(np.trace(covs, axis1=1, axis2=2), 1.0)
    assert (np.linalg.eigvalsh(covs) > 0).all()


def test_kappa_chance_and_perfect():
    y = np.repeat([1, 2, 3, 4], 10)
    assert core.kappa(y, y)[0] == 1.0
    assert abs(core.kappa(y, y % 4 + 1)[0] + 1 / 3) < 1e-9


def test_filter_bank_shapes():
    x = np.random.default_rng(1).standard_normal((2000, 4))
    out = core.filter_bank(x)
    assert len(out) == 9 and out[0].shape == x.shape


def test_mutual_info_prefers_informative_feature():
    rng = np.random.default_rng(2)
    y = np.repeat([1, 2, 3, 4], 50)
    X = rng.standard_normal((200, 3))
    X[:, 1] += y
    assert np.argmax(core.mutual_info(X, y)) == 1
