"""Tests for v0.4 additions: multiscale fusion, deadline metrics, IIIa metadata."""
import numpy as np

from eegmi.modern import deadline as dl
from eegmi.modern.multiscale import (MultiscaleFusion, expert_mask, nnls_weights, tangent_features,
                                     csp_lda_scores)


def _spd(rng, n, c, scale):
    A = rng.normal(size=(n, c, 3 * c))
    return np.einsum('nij,nkj->nik', A * scale[None, :, None], A) / (3 * c)


def _toy(rng, n=60, c=6, n_views=3):
    y = np.repeat(np.arange(3), n // 3)
    views = []
    for v in range(n_views):
        C = np.empty((n, c, c))
        for k in range(3):
            s = np.ones(c); s[k] = 3.0 + v
            C[y == k] = _spd(rng, np.sum(y == k), c, s)
        views.append(C)
    return np.stack(views), y


def test_tangent_features_identity_reference():
    rng = np.random.default_rng(0)
    C = _spd(rng, 20, 5, np.ones(5))
    F, Fq = tangent_features(C, C)
    assert F.shape == (20, 15) and np.allclose(F, Fq)
    assert abs(F.mean(0)).max() < 0.5          # projected around the training reference


def test_csp_lda_scores_are_probabilities():
    rng = np.random.default_rng(1)
    V, y = _toy(rng)
    P = csp_lda_scores(V[0], y, V[0], np.arange(3))
    assert np.allclose(P.sum(1), 1) and (P.argmax(1) == y).mean() > 0.8


def test_multiscale_fusion_learns_and_never_uses_query_labels():
    rng = np.random.default_rng(2)
    V, y = _toy(rng)
    groups = np.tile(np.arange(4), len(y) // 4 + 1)[:len(y)]
    m = MultiscaleFusion(np.arange(3)).fit(V, y, groups)
    assert m.w_.shape == (2 * V.shape[0],) and np.all(m.w_ >= 0) and m.w_.sum() > 0
    Vq, yq = _toy(np.random.default_rng(3))
    assert (m.predict(Vq) == yq).mean() > 0.8
    # weights depend only on training data: refit gives identical weights
    m2 = MultiscaleFusion(np.arange(3)).fit(V, y, groups)
    assert np.allclose(m.w_, m2.w_)


def test_expert_mask_layout():
    m = expert_mask(6, 'tangent', n_windows=3, first_window_only=True)
    assert m.sum() == 2 and m[0] and m[6] and not m[1]


def test_nnls_penalises_unstable_expert():
    rng = np.random.default_rng(4)
    y = np.repeat(np.arange(2), 40); g = np.tile(np.arange(4), 20)
    T = (y[:, None] == np.arange(2)) - 0.5
    good = T + 0.05 * rng.normal(size=T.shape)
    noisy = T * (g[:, None] % 2) * 2 + 0.3 * rng.normal(size=T.shape)   # perfect in half the runs only
    w = nnls_weights(np.stack([good, noisy]), y, g, np.arange(2))
    assert w[0] > w[1]


def test_correct_by_deadline_counts_late_and_rejected_as_failures():
    truth = np.array([0, 1, 2, 3])
    pred = np.array([0, 1, -1, 3])
    t = np.array([1000, 2500, 1500, 3200])
    c = dl.correct_by_deadline(pred, truth, t, [1000, 3000, 3500])
    assert np.allclose(c, [0.25, 0.5, 0.75])


def test_deadline_crossing_and_paired_outcomes():
    assert dl.deadline_crossings([0.1, 0.3, 0.6], [0.2, 0.4, 0.5], [2000, 2500, 3000]) == [3000.0]
    o = dl.paired_outcomes([0, 1, 2, -1], [0, 2, 2, 3], np.array([0, 1, 2, 3]))
    assert o == dict(both_correct=2, a_only=1, b_only=1, neither=0, net=0)


def test_early_vote_preserves_full_vote_labels():
    rng = np.random.default_rng(5)
    P = rng.integers(0, 4, size=(500, 3))
    pred, rel = dl.early_vote(P, [1700, 2200, 2700])
    assert np.array_equal(pred, dl.full_vote(P))
    assert np.all(rel[P[:, 0] == P[:, 1]] == 2200) and np.all(rel[P[:, 0] != P[:, 1]] == 2700)


def test_iiia_registered():
    from eegmi.modern.external import FS, SUBJECTS
    assert FS['iiia'] == 250 and SUBJECTS['iiia'] == [1, 2, 3]
