"""Multiclass CSP structure: one-vs-rest vs one-vs-one, m = 1 or 2 filters per side.

    python -m experiments.csp_structure [workers]

All rows: fixed filter bank, 2.5-4.5 s training window, MI top 36, linear SVM
(OVO voting), competition protocol (maximum kappa over the sliding window).
This script reads the raw GDF files directly (no cache needed).
"""
import sys

import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from eegmi import core
from ._common import save

CONFIGS = [
    ('OVR CSP m=1', dict(scheme='ovr', m=1)),
    ('OVR CSP m=2', dict(scheme='ovr', m=2)),
    ('OVO CSP m=1', dict(scheme='ovo', m=1)),
    ('OVO CSP m=2', dict(scheme='ovo', m=2)),
]


def svm():
    return make_pipeline(StandardScaler(), SVC(kernel='linear', C=1.0))


def prepare(sbj):
    d = core.load_subject(sbj)
    segs = []
    for sess in 'TE':
        segs.append([core.epochs(b, d[sess]['cue'], 1000).astype(np.float32)
                     for b in core.filter_bank(d[sess]['x'])])
        del d[sess]['x']
    return d, segs


def run(prep, scheme, m):
    d, (btr, bte) = prep
    ytr, yte = d['T']['y'], d['E']['y']
    ws = [core.fit_csp(core._norm_cov(b[:, :, 125:625].astype(float)), ytr, m, scheme) for b in btr]

    def feats(bands, o):
        return np.hstack([core.csp_features(b[:, :, o:o + 500].astype(float), w)
                          for b, w in zip(bands, ws)])

    Xtr = feats(btr, 125)
    sel = np.argsort(core.mutual_info(Xtr, ytr))[::-1][:36]
    model = svm().fit(Xtr[:, sel], ytr)
    best = -1
    for o in range(0, 501, 10):
        acc = np.mean(model.predict(feats(bte, o)[:, sel]) == yte)
        best = max(best, (acc - 0.25) / 0.75)
    return best


def job(sbj):
    prep = prepare(sbj)
    return [run(prep, **cfg) for _, cfg in CONFIGS]


if __name__ == '__main__':
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=int(sys.argv[1]) if len(sys.argv) > 1 else 3) as ex:
        res = np.array(list(ex.map(job, range(1, 10)))).T
    print(f"{'config':14s}" + ''.join(f'  S{s}  ' for s in range(1, 10)) + '  mean')
    for (name, _), ks in zip(CONFIGS, res):
        print(f'{name:14s}' + ''.join(f'{k:6.2f} ' for k in ks) + f'{np.mean(ks):6.3f}')
    save('csp_structure.npy', res)
