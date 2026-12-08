"""Building blocks for the four-class MI pipeline (BCI Competition IV 2a).

Reference Python implementation: filter bank, CSP (one-vs-one / one-vs-rest),
shrinkage covariance (SVCSP), mutual-information feature ranking and Cohen's kappa.
"""
import os

import numpy as np
from scipy.linalg import eigh
from scipy.signal import butter, sosfiltfilt

from .gdf import read_gdf

# BCI Competition IV dataset 2a must be downloaded separately (see README).
# Expected layout:  <DATA_DIR>/A01T.gdf ... A09E.gdf  and  <LABEL_DIR>/A01E.mat ... A09E.mat
DATA_DIR = os.environ.get('BCIC_IV_2A_DIR', os.path.join('data', 'BCICIV_2a'))
LABEL_DIR = os.environ.get('BCIC_IV_2A_LABELS', os.path.join(DATA_DIR, 'true_labels'))
FS = 250
BANDS = [(lo, lo + 4) for lo in range(4, 40, 4)]   # 9 bands, 4-40 Hz
CUE_TYPES = [769, 770, 771, 772]                    # left, right, feet, tongue


def load_subject(sbj):
    """Return continuous EEG (22 ch), trial-start positions and labels for T and E."""
    from scipy.io import loadmat
    out = {}
    for sess in 'TE':
        g = read_gdf(os.path.join(DATA_DIR, f'A0{sbj}{sess}.gdf'))
        x = g['data'][:, :22]
        x = np.where(np.isnan(x), 0.0, x)           # NaN (overflow/missing samples) -> 0
        if sess == 'T':
            m = np.isin(g['typ'], CUE_TYPES)
            cue = g['pos'][m]
            y = g['typ'][m] - 768                   # 1..4
            dur = g['dur'][m]
        else:
            m = g['typ'] == 783
            cue = g['pos'][m]
            dur = g['dur'][m]
            y = loadmat(os.path.join(LABEL_DIR, f'A0{sbj}E.mat'))['classlabel'].ravel().astype(int)
        out[sess] = {'x': x, 'cue': cue, 'y': y, 'dur': dur}
    return out


# ---------------------------------------------------------------- filtering
def filter_bank(x):
    """Band-pass x (samples x channels) into each of the 9 bands (zero-phase Butterworth,
    every band is filtered from the raw signal)."""
    out = []
    for lo, hi in BANDS:
        sos = butter(3, [lo / (FS / 2), hi / (FS / 2)], 'bandpass', output='sos')
        out.append(sosfiltfilt(sos, x, axis=0))
    return out


def epochs(x, starts, length):
    """Cut windows: returns trials x channels x samples."""
    idx = starts[:, None] + np.arange(length)[None, :]
    return x[idx].transpose(0, 2, 1)


# ---------------------------------------------------------------- CSP
def _norm_cov(ep):
    ep = ep - ep.mean(axis=2, keepdims=True)
    c = np.einsum('tcs,tds->tcd', ep, ep)
    return c / np.trace(c, axis1=1, axis2=2)[:, None, None]


def touloumis_shrinkage(ep, return_lambda=False):
    """Shrinkage covariance with a diagonal (variance) target, per trial.

    ep: trials x channels x samples (one estimate per trial). Intensity from
    Touloumis (2015) for the target T = diag(S):
        lambda = (Y2 + Y1^2 - 2 Y3) / (N Y2 + Y1^2 - (N + 1) Y3)
    where N is the number of SAMPLES, Y1 = tr(S), and Y2, Y3 are the
    nonparametric unbiased estimators of tr(Sigma^2) and tr(diag(Sigma)^2)
    (Himeno & Yamada 2014).
    Returns trace-normalised shrunk covariances (and lambdas if asked).
    """
    covs, lams = [], []
    for x in ep:
        x = x - x.mean(axis=1, keepdims=True)
        p, n = x.shape
        s = x @ x.T / (n - 1)
        c0 = (n - 1) / (n * (n - 2) * (n - 3))
        y1 = np.trace(s)
        q = np.sum(np.sum(x ** 2, axis=0) ** 2) / (n - 1)
        y2 = c0 * ((n - 1) * (n - 2) * np.sum(s * s) + y1 ** 2 - n * q)
        d = np.diag(s)
        qa = np.sum(x ** 4, axis=1) / (n - 1)
        y3 = np.sum(c0 * ((n - 1) * (n - 2) * d ** 2 + d ** 2 - n * qa))
        lam = (y2 + y1 ** 2 - 2 * y3) / (n * y2 + y1 ** 2 - (n + 1) * y3)
        lam = float(np.clip(lam, 0, 1))
        c = (1 - lam) * s + lam * np.diag(d)
        covs.append(c / np.trace(c))
        lams.append(lam)
    covs = np.array(covs)
    return (covs, np.array(lams)) if return_lambda else covs


def window_covs(ep):
    """Sample covariance of each window (trials x ch x samples) -> trials x ch x ch."""
    ep = ep - ep.mean(axis=2, keepdims=True)
    return np.einsum('tcs,tds->tcd', ep, ep) / (ep.shape[2] - 1)


def features_from_covs(covs, ws):
    """CSP log-variance features computed from window covariances.

    var(w' x) = w' C w, so features need only the covariance of each window.
    """
    feats = []
    for w in ws:
        v = np.einsum('cf,tcd,df->tf', w, covs, w)
        feats.append(np.log10(v / v.sum(axis=1, keepdims=True)))
    return np.hstack(feats)


def csp_filters(c1, c2, m):
    """Mean covariances of two classes -> 2m spatial filters (channels x 2m)."""
    ra, rb = c1.mean(axis=0), c2.mean(axis=0)
    # Whiten the composite covariance on its non-zero subspace, then
    # diagonalise class A. Same filters (and scaling W' R W = I) as the
    # generalised problem eig(Ra, Ra + Rb), but also works when ICA has
    # removed components and the covariances are rank-deficient.
    lam, v = np.linalg.eigh(ra + rb)
    keep = lam > lam.max() * 1e-10
    p = v[:, keep] / np.sqrt(lam[keep])
    vals, u = np.linalg.eigh(p.T @ ra @ p)
    vecs = p @ u[:, np.argsort(vals)[::-1]]
    return np.hstack([vecs[:, :m], vecs[:, -m:]])


def pairs(scheme):
    if scheme == 'ovr':
        return [((k,), tuple(j for j in range(1, 5) if j != k)) for k in range(1, 5)]
    return [((a,), (b,)) for a in range(1, 5) for b in range(a + 1, 5)]


def fit_csp(covs, y, m, scheme):
    """List of filter matrices, one per binary problem."""
    ws = []
    for ca, cb in pairs(scheme):
        ws.append(csp_filters(covs[np.isin(y, ca)], covs[np.isin(y, cb)], m))
    return ws


def csp_features(ep, ws):
    """log10 of normalised variance of each projected signal."""
    feats = []
    ep = ep - ep.mean(axis=2, keepdims=True)
    for w in ws:
        z = np.einsum('cf,tcs->tfs', w, ep)
        v = z.var(axis=2, ddof=1)
        feats.append(np.log10(v / v.sum(axis=1, keepdims=True)))
    return np.hstack(feats)


# ---------------------------------------------------------------- selection
def mutual_info(X, y, nbins=15):
    """Histogram MI between each feature and the label ."""
    classes = np.unique(y)
    py = np.array([(y == c).mean() for c in classes])
    mi = np.zeros(X.shape[1])
    for i in range(X.shape[1]):
        edges = np.linspace(X[:, i].min(), X[:, i].max(), nbins + 1)
        b = np.clip(np.digitize(X[:, i], edges[1:-1]), 0, nbins - 1)
        pxy = np.zeros((nbins, len(classes)))
        for j, c in enumerate(classes):
            pxy[:, j] = np.bincount(b[y == c], minlength=nbins) / len(y)
        px = pxy.sum(axis=1)
        nz = pxy > 0
        mi[i] = np.sum(pxy[nz] * np.log2(pxy[nz] / np.outer(px, py)[nz]))
    return mi


# ---------------------------------------------------------------- metrics
def kappa(y_true, y_pred, n_classes=4):
    acc = np.mean(y_true == y_pred)
    pe = 1.0 / n_classes
    return (acc - pe) / (1 - pe), acc
