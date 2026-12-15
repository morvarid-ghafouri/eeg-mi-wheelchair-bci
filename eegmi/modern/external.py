"""External public motor-imagery datasets on a common footing (v0.3).

Every dataset is turned into *segments*: continuous EEG arrays (n_channels, n_samples) with cue
sample indices, labels and a train/test split flag. Band filtering is applied to the whole segment
before the analysis window is cut, so filter transients never fall inside the window.

Datasets (both use the same 22-channel sensorimotor montage as BCI IV 2a):

* ``weibo``     Weibo et al. 2014 (PLoS ONE 9:e114853; data doi:10.7910/DVN/27306, Harvard Dataverse),
                10 subjects, 200 Hz, one session of 7 x 80 randomised trials of 8 s, cue at 3 s.
                Classes used: left hand, right hand, feet (3-class) and + rest (4-class).
                Split: chronological, the earlier 2/3 of the MI trials (and of the rest trials, which form a
                separate block at the end of each file) -> train, the later 1/3 -> test.
* ``physionet`` PhysioNet EEG Motor Movement/Imagery DB (Schalk et al. 2004, IEEE TBME 51:1034;
                ODC-By 1.0), 105 subjects (88, 92, 100, 104 excluded), 160 Hz, imagery runs only.
                Classes: left fist, right fist (runs 4/8/12), both feet (runs 6/10/14), rest (T0).
                Split: chronological, runs 4, 6, 8, 10 -> train, runs 12, 14 -> test.
* ``iiia``      BCI Competition III dataset IIIa (Graz; Blankertz et al. 2006, IEEE TNSRE 14:153), 3 subjects
                (k3b, k6b, l1b), 60 channels at 250 Hz (all 60 used; no 22-channel montage available by name),
                four classes LEFT HAND, RIGHT HAND, FEET, TONGUE (codes 0-3; here code 3 is TONGUE, not rest).
                Split: the official competition split (labelled trials -> train, the 783 'unknown' trials
                -> test, labels from the released true_label_*.txt). Added in v0.4 (suggested by the
                Dec-2026 pipeline of M. Ghafouri).
"""
import hashlib
import json
import os
from functools import lru_cache

import numpy as np
import scipy.io as sio
from scipy.signal import butter, sosfiltfilt
from pyriemann.estimation import Covariances

CACHE = os.environ.get('EEGMI_X_CACHE', os.path.join('cache', 'xcov'))
MNE_DATA = os.environ.get('MNE_DATA', os.path.join('cache', 'mne_data'))
PHYSIONET_DIR = os.environ.get('PHYSIONET_DIR', os.path.join('cache', 'physionet'))
MONTAGE22 = ('Fz', 'FC3', 'FC1', 'FCz', 'FC2', 'FC4', 'C5', 'C3', 'C1', 'Cz', 'C2', 'C4', 'C6',
             'CP3', 'CP1', 'CPz', 'CP2', 'CP4', 'P1', 'Pz', 'P2', 'POz')
CLASSES = ('left_hand', 'right_hand', 'feet', 'rest')
WEIBO_CH = ("Fp1 Fpz Fp2 AF3 AF4 F7 F5 F3 F1 Fz F2 F4 F6 F8 FT7 FC5 FC3 FC1 FCz FC2 FC4 FC6 FT8 T7 C5 "
            "C3 C1 Cz C2 C4 C6 T8 TP7 CP5 CP3 CP1 CPz CP2 CP4 CP6 TP8 P7 P5 P3 P1 Pz P2 P4 P6 P8 PO7 "
            "PO5 PO3 POz PO4 PO6 PO8 CB1 O1 Oz O2 CB2 VEO HEO").split()
SUBJECTS = {'weibo': list(range(1, 11)),
            'physionet': [s for s in range(1, 110) if s not in (88, 92, 100, 104)],
            'iiia': [1, 2, 3]}
FS = {'weibo': 200, 'physionet': 160, 'iiia': 250}
IIIA_DIR = os.environ.get('IIIA_DIR', os.path.join('cache', 'iiia'))
IIIA_NAMES = {1: 'k3b', 2: 'k6b', 3: 'l1b'}


def _fill_nan(x):
    """Linear interpolation of missing samples per channel (GDF stores outages as NaN)."""
    x = x.copy()
    for ch in x:
        bad = ~np.isfinite(ch)
        if bad.any():
            good = np.flatnonzero(~bad)
            ch[bad] = np.interp(np.flatnonzero(bad), good, ch[good]) if len(good) else 0.0
    return x


@lru_cache(maxsize=8)
def segments(dataset, subject):
    """Return list of dict(x=(22, T) float64 [uV], cues=int array, y=int array, train=bool array)."""
    if dataset == 'weibo':
        m = sio.loadmat(os.path.join(MNE_DATA, 'MNE-weibo-2014', f'subject_{subject}.mat'))
        lab = m['label'].ravel().astype(int)
        code = {1: 0, 2: 1, 4: 2, 7: 3}            # left hand, right hand, feet, rest
        keep = np.flatnonzero(np.isin(lab, list(code)))
        idx = [WEIBO_CH.index(c) for c in MONTAGE22]
        # File order is used as time order. The rest trials form a separate block at the end of each file,
        # so MI trials and rest trials are each split 2/3 (train, earlier) : 1/3 (test, later).
        is_rest = lab[keep] == 7
        rank = np.zeros(len(keep), int)
        for g in (False, True):
            rank[is_rest == g] = np.arange(np.sum(is_rest == g))
        n_g = np.where(is_rest, is_rest.sum(), (~is_rest).sum())
        segs = []
        for j, t in enumerate(keep):
            x = m['data'][idx, :, t].astype(np.float64)
            segs.append(dict(x=x - x.mean(1, keepdims=True), cues=np.array([3 * 200]),
                             y=np.array([code[lab[t]]]), train=np.array([rank[j] < 2 * n_g[j] // 3])))
        return segs
    if dataset == 'iiia':
        import mne
        mne.set_log_level('ERROR')
        name = IIIA_NAMES[subject]
        raw = mne.io.read_raw_gdf(os.path.join(IIIA_DIR, f'{name}.gdf'), preload=True)
        x = _fill_nan(raw.get_data() * 1e6)
        assert raw.info['sfreq'] == 250 and x.shape[0] == 60
        ann = [(int(round(o * 250)), d) for o, d in zip(raw.annotations.onset, raw.annotations.description)]
        cue = [(c, d) for c, d in ann if d in ('769', '770', '771', '772', '783')]
        truth = np.loadtxt(os.path.join(IIIA_DIR, f'true_label_{name[:2]}.txt'), dtype=int)
        assert len(truth) == len(cue), (len(truth), len(cue))
        known = np.array([d != '783' for _, d in cue])
        given = np.array([int(d) - 768 for _, d in cue])
        assert np.array_equal(given[known], truth[known]), 'label order mismatch'
        x = x - np.median(x, axis=1, keepdims=True)
        return [dict(x=x, cues=np.array([c for c, _ in cue]), y=truth - 1, train=known)]
    if dataset == 'physionet':
        import mne
        mne.set_log_level('ERROR')
        segs = []
        for run in (4, 6, 8, 10, 12, 14):
            raw = mne.io.read_raw_edf(os.path.join(PHYSIONET_DIR, f'S{subject:03d}R{run:02d}.edf'), preload=True)
            names = [c.strip('.').upper() for c in raw.ch_names]
            idx = [names.index(c.upper()) for c in MONTAGE22]
            x = raw.get_data()[idx] * 1e6
            fs = raw.info['sfreq']
            assert fs == 160
            cues, y = [], []
            for on, desc in zip(raw.annotations.onset, raw.annotations.description):
                if desc == 'T0':
                    lab = 3
                elif run in (4, 8, 12):
                    lab = 0 if desc == 'T1' else 1
                else:
                    if desc == 'T1':
                        continue                    # both fists: not used
                    lab = 2
                c = int(round(on * fs))
                if c + int(4.0 * fs) <= x.shape[1] and c > 0:
                    cues.append(c); y.append(lab)
            segs.append(dict(x=x, cues=np.array(cues), y=np.array(y), train=np.full(len(y), run <= 10)))
        return segs
    raise ValueError(dataset)


def _bandpass(x, lo, hi, fs, order=4):
    sos = butter(order, [lo, hi], btype='band', fs=fs, output='sos')
    return sosfiltfilt(sos, x, axis=-1)


def shrink_diag_cov(X):
    """Schafer-Strimmer (2005) 'target D' shrinkage covariance of epochs X (n, c, t).

    Port of the thesis' diagonal-shrinkage covariance (used for its shrinkage-regularised CSP):
    shrink the off-diagonal entries towards zero with an analytic, per-trial intensity."""
    X = X - X.mean(-1, keepdims=True)
    n, c, t = X.shape
    out = np.empty((n, c, c))
    for i in range(n):
        x = X[i]
        S = x @ x.T / t
        W = np.einsum('it,jt->tij', x, x)
        var = t / (t - 1) ** 2 * ((W - S) ** 2).sum(0)
        off = ~np.eye(c, dtype=bool)
        lam = np.clip(var[off].sum() / max((S[off] ** 2).sum(), 1e-30), 0, 1)
        out[i] = (1 - lam) * S + lam * np.diag(np.diag(S))
    return out


def _key(**kw):
    return hashlib.md5(json.dumps(kw, sort_keys=True).encode()).hexdigest()[:12]


def epochs(dataset, subject, window, band, classes=(0, 1, 2), crops=None):
    """Band-passed epochs (n, 22, t), labels, train mask. ``crops``: list of window offsets [s]
    (each crop becomes an extra epoch; returns also a crop->trial index)."""
    fs = FS[dataset]
    offs = crops if crops is not None else [0.0]
    Xs, ys, tr, tid = [], [], [], []
    k = 0
    for seg in segments(dataset, subject):
        sel = np.isin(seg['y'], classes)
        if not sel.any():
            continue
        xf = _bandpass(seg['x'], band[0], band[1], fs) if band else seg['x']
        for c, lab, t in zip(seg['cues'][sel], seg['y'][sel], seg['train'][sel]):
            for o in offs:
                n0, n1 = int(round((window[0] + o) * fs)), int(round((window[1] + o) * fs))
                Xs.append(xf[:, c + n0:c + n1]); ys.append(lab); tr.append(t); tid.append(k)
            k += 1
    return np.stack(Xs), np.array(ys), np.array(tr), np.array(tid)


def band_covs(dataset, subject, window, bands, estimator='oas', classes=(0, 1, 2), crops=None):
    """Covariance tensor C (n, n_bands, 22, 22), labels y, train mask, trial id (cached)."""
    os.makedirs(CACHE, exist_ok=True)
    f = os.path.join(CACHE, f'{dataset}_{subject:03d}_' + _key(w=window, b=bands, e=estimator,
                                                               c=list(classes), k=crops) + '.npz')
    if os.path.exists(f):
        z = np.load(f)
        return z['C'], z['y'], z['train'], z['tid']
    Cs = []
    for band in bands:
        X, y, tr, tid = epochs(dataset, subject, window, band, classes, crops)
        Cs.append(shrink_diag_cov(X) if estimator == 'sdiag' else Covariances(estimator).fit_transform(X))
    C = np.stack(Cs, 1)
    np.savez_compressed(f, C=C, y=y, train=tr, tid=tid)
    return C, y, tr, tid
