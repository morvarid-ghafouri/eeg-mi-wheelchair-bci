"""Algorithms ported from the (corrected) thesis MATLAB code, see ``matlab/README.md``.

* ``fdr_score``      multi-class Fisher discriminant ratio for feature ranking (bfcsp_fdr.m)
* ``VoteClassifier`` majority vote of shrinkage-LDA, 5-NN and nearest class mean
                     (FBcsp_voting_edit_final.m; ties broken by the LDA, not by the smallest label)
* ``sffs``           sequential floating forward selection scored by inner CV on training data only
                     (mySFFS_C.m scored subsets on the test set)
* ``fbcsp_fdr`` / ``fbcsp_vote``   FBCSP variants built from these parts
The diagonal-target shrinkage covariance of the thesis' shrinkage CSP is
:func:`eegmi.modern.external.shrink_diag_cov` (estimator ``'sdiag'``).
"""
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier, NearestCentroid
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .decoders import OVRCSP


def fdr_score(X, y):
    """Sum over class pairs of (mu_a - mu_b)^2 / (var_a + var_b), per feature."""
    cls = np.unique(y)
    s = np.zeros(X.shape[1])
    for i, a in enumerate(cls):
        for b in cls[i + 1:]:
            Xa, Xb = X[y == a], X[y == b]
            s += (Xa.mean(0) - Xb.mean(0)) ** 2 / (Xa.var(0, ddof=1) + Xb.var(0, ddof=1) + 1e-12)
    return s


class VoteClassifier(BaseEstimator, ClassifierMixin):
    """Hard majority vote of shrinkage LDA, kNN (k=5, z-scored) and nearest centroid.

    ``predict_proba`` returns vote fractions (with the LDA posterior as a small tie-breaker)."""

    def __init__(self, k=5):
        self.k = k

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        self.lda_ = LinearDiscriminantAnalysis(solver='lsqr', shrinkage='auto').fit(X, y)
        self.knn_ = make_pipeline(StandardScaler(), KNeighborsClassifier(self.k)).fit(X, y)
        self.nc_ = NearestCentroid().fit(X, y)
        return self

    def predict_proba(self, X):
        P = np.zeros((len(X), len(self.classes_)))
        for m in (self.lda_, self.knn_, self.nc_):
            P[np.arange(len(X)), np.searchsorted(self.classes_, m.predict(X))] += 1
        return (P + 1e-3 * self.lda_.predict_proba(X)) / (3 + 1e-3)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(1)]


def fbcsp_fdr(k=16, m=2):
    return make_pipeline(OVRCSP(m=m), SelectKBest(fdr_score, k=k),
                         LinearDiscriminantAnalysis(solver='lsqr', shrinkage='auto'))


def fbcsp_vote(k=16, m=2, seed=0):
    sel = SelectKBest(lambda X, y: mutual_info_classif(X, y, random_state=seed), k=k)
    return make_pipeline(OVRCSP(m=m), sel, VoteClassifier())


def sffs(X, y, max_features=12, n_splits=5, seed=0, estimator=None):
    """Sequential floating forward selection on TRAINING data; returns the best subset found."""
    est = estimator or LinearDiscriminantAnalysis(solver='lsqr', shrinkage='auto')
    cv = StratifiedKFold(n_splits, shuffle=True, random_state=seed)
    score = lambda idx: cross_val_score(est, X[:, idx], y, cv=cv).mean()  # noqa: E731
    sel, best = [], {}
    for _ in range(4 * max_features):
        if len(sel) >= max_features:
            break
        rest = [j for j in range(X.shape[1]) if j not in sel]
        s = [score(sel + [j]) for j in rest]
        sel = sel + [rest[int(np.argmax(s))]]
        if max(s) > best.get(len(sel), (-1,))[0]:
            best[len(sel)] = (max(s), list(sel))
        while len(sel) > 2:
            s2 = [score([f for f in sel if f != j]) for j in sel]
            if max(s2) > best.get(len(sel) - 1, (-1,))[0] + 1e-9:
                sel = [f for f in sel if f != sel[int(np.argmax(s2))]]
                best[len(sel)] = (max(s2), list(sel))
            else:
                break
    return max(best.values(), key=lambda t: t[0])[1]
