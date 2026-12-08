"""Shared helpers for the experiment scripts."""
import os

import numpy as np

RESULTS_DIR = os.environ.get('EEGMI_RESULTS_DIR', 'results')

# Baseline configuration: fixed-width filter bank (9 x 4 Hz, 4-40 Hz), one-vs-one CSP (m = 2),
# top-36 mutual-information features, linear SVM.
BASE = dict(mode='fb', csp='csp', scheme='ovo', m=2, select='mi', k=36, clf='svm')


def save(name, obj):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    np.save(os.path.join(RESULTS_DIR, name), obj, allow_pickle=True)
