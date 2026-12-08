"""Decoders operating on band-covariance tensors C (n, n_bands, c, c).

* ``FBCSP``  : one-vs-rest CSP per band (m pairs), log-variance, mutual-information
               feature selection, shrinkage LDA (Ang et al. 2012; MOABB-style LDA classifier).
* ``MDM``    : minimum distance to Riemannian mean (Barachant et al. 2012), single band.
* ``TS``     : tangent-space projection at the Riemannian mean + linear classifier
               (logistic regression or linear SVM), single band or filter bank (FB-TS).

``Align`` re-centres each session separately (fit_transform on the training session,
``transform_session`` on the test session), see :mod:`eegmi.modern.align`.
"""
import numpy as np
from scipy.linalg import eigh
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from pyriemann.classification import MDM as _MDM
from pyriemann.tangentspace import TangentSpace
from pyriemann.utils.mean import mean_riemann
from pyriemann.utils.base import invsqrtm


def align_session(C, mode):
    """Re-centre one session's covariance tensor (n, b, c, c). mode in {None, 'ea', 'ra'}."""
    if mode is None:
        return C
    out = np.empty_like(C)
    for b in range(C.shape[1]):
        M = C[:, b].mean(0) if mode == 'ea' else mean_riemann(C[:, b])
        R = invsqrtm(M)
        out[:, b] = R @ C[:, b] @ R
    return out


class OVRCSP(BaseEstimator, TransformerMixin):
    """One-vs-rest CSP per band on covariance tensors; outputs normalised log-variances."""

    def __init__(self, m=2):
        self.m = m

    def fit(self, C, y):
        self.classes_ = np.unique(y)
        self.W_ = []
        for b in range(C.shape[1]):
            Wb = []
            for k in self.classes_:
                Ck, Cr = C[y == k, b].mean(0), C[y != k, b].mean(0)
                w, V = eigh(Ck, Ck + Cr)
                Wb.append(np.concatenate([V[:, :self.m], V[:, -self.m:]], axis=1))
            self.W_.append(np.concatenate(Wb, axis=1))
        return self

    def transform(self, C):
        F = []
        for b, W in enumerate(self.W_):
            v = np.einsum('ck,ncd,dk->nk', W, C[:, b], W)
            F.append(np.log(v / v.sum(1, keepdims=True)))
        return np.concatenate(F, axis=1)


def fbcsp(k=16, m=2, seed=0):
    sel = SelectKBest(lambda X, y: mutual_info_classif(X, y, random_state=seed), k=k)
    return make_pipeline(OVRCSP(m=m), sel, LinearDiscriminantAnalysis(solver='lsqr', shrinkage='auto'))


class BandTS(BaseEstimator, TransformerMixin):
    """Tangent-space features of every band, concatenated."""

    def fit(self, C, y=None):
        self.ts_ = [TangentSpace(metric='riemann').fit(C[:, b]) for b in range(C.shape[1])]
        return self

    def transform(self, C):
        return np.concatenate([ts.transform(C[:, b]) for b, ts in enumerate(self.ts_)], axis=1)


class FirstBand(BaseEstimator, TransformerMixin):
    def fit(self, C, y=None):
        return self

    def transform(self, C):
        return C[:, 0]


def mdm():
    return make_pipeline(FirstBand(), _MDM(metric='riemann'))


def ts_lr(C=1.0, seed=0):
    return make_pipeline(BandTS(), StandardScaler(),
                         LogisticRegression(C=C, max_iter=5000, random_state=seed))


def ts_svm(C=1.0, seed=0):
    return make_pipeline(BandTS(), StandardScaler(),
                         SVC(kernel='linear', C=C, random_state=seed))
