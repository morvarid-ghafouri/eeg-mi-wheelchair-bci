"""Filter bank alone vs ICA artefact removal + filter bank.

    python -m eegmi.cache ica_fb 3
    python -m experiments.ica_preprocessing [workers]

FastICA is fit on session 1 only; components correlated with the EOG channels
(|r| > 0.3, at most 3) are removed (see eegmi/ica.py).
"""
import sys

from eegmi import pipeline as P
from ._common import BASE, save

CONFIGS = [('baseline (filter bank)', BASE), ('ICA + filter bank', dict(BASE, mode='ica_fb'))]

if __name__ == '__main__':
    res = P.run_configs(CONFIGS, workers=int(sys.argv[1]) if len(sys.argv) > 1 else 3)
    print('Kappa, maximum over the sliding window (competition protocol)')
    print(P.report(res, 'kappa_max', baseline='baseline (filter bank)'))
    print('\nKappa, fixed window 2.5-4.5 s')
    print(P.report(res, 'kappa_fixed', baseline='baseline (filter bank)'))
    save('ica_preprocessing.npy', res)
