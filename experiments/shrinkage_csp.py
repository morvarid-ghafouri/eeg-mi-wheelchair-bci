"""CSP vs shrinkage-covariance CSP (SVCSP), everything else as in the baseline.

    python -m experiments.shrinkage_csp [workers]
"""
import sys

import numpy as np

from eegmi import cache, pipeline as P
from ._common import BASE, save

CONFIGS = [('baseline (CSP)', BASE), ('SVCSP', dict(BASE, csp='svcsp'))]

if __name__ == '__main__':
    res = P.run_configs(CONFIGS, workers=int(sys.argv[1]) if len(sys.argv) > 1 else 4)
    print('Kappa, maximum over the sliding window (competition protocol)')
    print(P.report(res, 'kappa_max', baseline='baseline (CSP)'))
    print('\nKappa, fixed window 2.5-4.5 s')
    print(P.report(res, 'kappa_fixed', baseline='baseline (CSP)'))
    lam = np.array([cache.load(s)['tr_lam'].mean() for s in range(1, 10)])
    print('\nMean shrinkage intensity per subject:', np.round(lam, 4))
    save('shrinkage_csp.npy', res)
