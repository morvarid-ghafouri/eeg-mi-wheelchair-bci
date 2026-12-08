"""Baseline on BCI Competition IV dataset 2a (trained on session 1, tested on session 2).

    python -m experiments.run_baseline [workers]

Prints Cohen's kappa per subject for (i) the competition protocol (maximum over a sliding
2-s window) and (ii) a fixed 2.5-4.5 s window. Needs the cached covariances:
    python -m eegmi.cache fb 3
"""
import sys

from eegmi import pipeline as P
from ._common import BASE, save

if __name__ == '__main__':
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    res = P.run_configs([('baseline', BASE)], workers=workers)
    print('Kappa, maximum over the sliding window (competition protocol)')
    print(P.report(res, 'kappa_max'))
    print('\nKappa, fixed window 2.5-4.5 s')
    print(P.report(res, 'kappa_fixed'))
    save('baseline.npy', res)
