"""Deadline-based reporting of sequential (early-stopping) MI decisions, v0.4.

Generalises the evaluation used in M. Ghafouri's Dec-2026 replay study ("Decision deadlines in motor
imagery EEG"): a decoder that is faster *on average* can deliver fewer correct commands by a given
deadline. Every trial stays in the denominator; late and rejected (abstained) trials are failures.

Conventions: ``pred`` holds class labels, with ``reject`` (default -1) for abstentions;
``release_ms`` is the cue-relative time at which the decision was released.
"""
import numpy as np


def correct_by_deadline(pred, truth, release_ms, deadlines_ms, reject=-1):
    """Fraction of ALL trials answered correctly no later than each deadline."""
    pred, truth, t = np.asarray(pred), np.asarray(truth), np.asarray(release_ms, float)
    ok = (pred == truth) & (pred != reject)
    return np.array([np.mean(ok & (t <= d)) for d in np.atleast_1d(deadlines_ms)])


def deadline_crossings(curve_a, curve_b, deadlines_ms):
    """Deadlines at which the ranking of two policies flips (sign change of curve_a - curve_b)."""
    d = np.sign(np.asarray(curve_a) - np.asarray(curve_b))
    nz = np.flatnonzero(d)
    return [float(np.asarray(deadlines_ms)[j]) for i, j in zip(nz[:-1], nz[1:]) if d[i] != d[j]]


def paired_outcomes(pred_a, pred_b, truth, reject=-1):
    """Trial-paired 2x2 outcome counts of two policies on the same trials (abstentions count as wrong)."""
    a = (np.asarray(pred_a) == truth) & (np.asarray(pred_a) != reject)
    b = (np.asarray(pred_b) == truth) & (np.asarray(pred_b) != reject)
    return dict(both_correct=int(np.sum(a & b)), a_only=int(np.sum(a & ~b)),
                b_only=int(np.sum(~a & b)), neither=int(np.sum(~a & ~b)), net=int(np.sum(a & ~b) - np.sum(~a & b)))


def early_vote(seq_preds, seq_times_ms, reject=-1):
    """Three-output majority vote with early release.

    ``seq_preds`` (n_trials, 3) are the labels of three successive decoder outputs and ``seq_times_ms``
    (3,) their cue-relative times. If the first two agree, release at the second output; otherwise wait
    for the third and take the majority; three different labels -> ``reject`` at the third output.
    Returns (pred, release_ms). The final labels equal those of the full three-output vote."""
    P = np.asarray(seq_preds)
    t = np.asarray(seq_times_ms, float)
    pred = np.full(len(P), reject)
    rel = np.full(len(P), t[2])
    agree12 = P[:, 0] == P[:, 1]
    pred[agree12], rel[agree12] = P[agree12, 0], t[1]
    rest = ~agree12
    m13, m23 = P[:, 0] == P[:, 2], P[:, 1] == P[:, 2]
    pred[rest & m13] = P[rest & m13, 0]
    pred[rest & m23] = P[rest & m23, 1]
    return pred, rel


def full_vote(seq_preds, reject=-1):
    P = np.asarray(seq_preds)
    out = np.full(len(P), reject)
    for i, (a, b, c) in enumerate(P):
        out[i] = a if a in (b, c) else (b if b == c else reject)
    return out
