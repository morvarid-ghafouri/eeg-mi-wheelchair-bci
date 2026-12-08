"""Single and ensemble classifiers on the baseline features (only the classifier changes).

    python -m experiments.classifiers [workers]

Voting and stacking combine SVM, LDA and KNN; bagging and AdaBoost use 10 linear-SVM
base models. p-values are two-sided Wilcoxon signed-rank tests against the baseline (n = 9,
uncorrected for multiple comparisons).
"""
import sys

from eegmi import pipeline as P
from ._common import BASE, save

CONFIGS = [('baseline (SVM)', BASE)] + [
    (name, dict(BASE, clf=name)) for name in
    ['lda', 'knn', 'tree', 'voting', 'stacking', 'bagging', 'adaboost']]

if __name__ == '__main__':
    res = P.run_configs(CONFIGS, workers=int(sys.argv[1]) if len(sys.argv) > 1 else 4)
    print('Kappa, maximum over the sliding window (competition protocol)')
    print(P.report(res, 'kappa_max', baseline='baseline (SVM)'))
    print('\nKappa, fixed window 2.5-4.5 s')
    print(P.report(res, 'kappa_fixed', baseline='baseline (SVM)'))
    save('classifiers.npy', res)
