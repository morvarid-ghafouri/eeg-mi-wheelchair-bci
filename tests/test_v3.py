"""Tests for the v0.3 modules (ported MATLAB algorithms and new methods)."""
import numpy as np
import pytest

from eegmi.modern.external import shrink_diag_cov
from eegmi.modern.novel import average_crops, crop_offsets, identity_ts, simplex_weights, CrossSubjectTS
from eegmi.modern.ported import VoteClassifier, fbcsp_fdr, fbcsp_vote, fdr_score, sffs


def _covs(n=60, c=6, b=2, seed=0):
    rng = np.random.default_rng(seed)
    y = np.repeat([0, 1, 2], n // 3)
    X = rng.standard_normal((n, c, 200))
    for k in range(3):
        X[y == k, k] *= 2.0                       # class-specific channel power
    C = np.einsum('nct,ndt->ncd', X, X) / 200
    return np.repeat(C[:, None], b, 1), y, X


def test_shrink_diag_cov_spd_and_diagonal_kept():
    _, _, X = _covs()
    S = shrink_diag_cov(X[:3, :, :20])            # few samples -> strong shrinkage
    for s, x in zip(S, X[:3, :, :20]):
        xc = x - x.mean(1, keepdims=True)
        assert np.allclose(np.diag(s), np.diag(xc @ xc.T / xc.shape[1]))
        assert np.all(np.linalg.eigvalsh(s) > 0)


def test_fdr_score_ranks_informative_feature_first():
    rng = np.random.default_rng(1)
    y = np.repeat([0, 1], 50)
    X = rng.standard_normal((100, 5)); X[:, 3] += 3 * y
    assert np.argmax(fdr_score(X, y)) == 3


def test_vote_and_fdr_pipelines_learn():
    C, y, _ = _covs()
    for m in (fbcsp_fdr(k=4), fbcsp_vote(k=4)):
        assert (m.fit(C[::2], y[::2]).predict(C[1::2]) == y[1::2]).mean() > 0.8
    P = VoteClassifier().fit(C[:, 0, 0, :1], y).predict_proba(C[:5, 0, 0, :1])
    assert np.allclose(P.sum(1), 1)


def test_sffs_finds_informative_features():
    rng = np.random.default_rng(2)
    y = np.repeat([0, 1], 40)
    X = rng.standard_normal((80, 8)); X[:, 2] += 2 * y; X[:, 5] -= 2 * y
    sel = sffs(X, y, max_features=4)
    assert {2, 5} & set(sel)


def test_identity_ts_is_zero_at_identity_and_dimension():
    C = np.tile(np.eye(4), (3, 2, 1, 1))
    F = identity_ts(C)
    assert F.shape == (3, 2 * 10) and np.allclose(F, 0)


def test_crops_and_simplex():
    assert crop_offsets(2.0, 4.0) == [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5]
    P = np.array([[1, 0], [0, 1], [1, 0], [1, 0]], float)
    A, u = average_crops(P, np.array([0, 0, 1, 1]))
    assert np.allclose(A, [[.5, .5], [1, 0]]) and list(u) == [0, 1]
    W = simplex_weights(3)
    assert len(W) == 15 and all(abs(sum(w) - 1) < 1e-9 for w in W)


def test_cross_subject_ts_probabilities():
    rng = np.random.default_rng(3)
    F = rng.standard_normal((60, 5)); y = np.repeat([0, 1, 2], 20); F[:, 0] += y
    P = CrossSubjectTS().fit(F, y).predict_proba(F)
    assert P.shape == (60, 3) and np.allclose(P.sum(1), 1)
