"""Evaluation pipeline on cached covariances (BCI IV 2a).

A configuration is a dict:
  mode      'fb' | 'ica_fb'          preprocessing (cache file)
  csp       'csp' | 'svcsp'          covariance used to fit the filters
  scheme    'ovo' | 'ovr', m         multiclass CSP structure
  select    'mi' (top k)             feature selection (wrapper selection is withheld)
  k         number of MI features (default 36)
  clf       classifier name (see make_clf)
Training uses only session 1 (T). Session 2 (E) is used once, for the
final score: kappa at the fixed 2.5-4.5 s window and the maximum kappa over
the sliding 2-s window (competition protocol).
"""
import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import (AdaBoostClassifier, BaggingClassifier,
                              StackingClassifier, VotingClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from . import cache, core

SEED = 0


# ---------------------------------------------------------------- classifiers
def make_clf(name, n_models=10):
    svm = make_pipeline(StandardScaler(), SVC(kernel='linear', C=1.0))
    lda = LinearDiscriminantAnalysis()
    knn = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5))
    if name == 'svm':
        return svm
    if name == 'lda':
        return lda
    if name == 'knn':
        return knn
    if name == 'tree':
        return DecisionTreeClassifier(random_state=SEED)
    if name == 'voting':
        return VotingClassifier([('svm', svm), ('lda', lda), ('knn', knn)], voting='hard')
    if name == 'stacking':
        return StackingClassifier([('svm', svm), ('lda', lda), ('knn', knn)],
                                  final_estimator=LogisticRegression(max_iter=1000),
                                  cv=5)
    if name == 'bagging':
        return BaggingClassifier(svm, n_estimators=n_models, random_state=SEED)
    if name == 'adaboost':
        base = SVC(kernel='linear', C=1.0)
        return make_pipeline(StandardScaler(),
                             AdaBoostClassifier(base, n_estimators=n_models,
                                                algorithm='SAMME', random_state=SEED))
    raise ValueError(name)


# ---------------------------------------------------------------- features
def fit_filters(fit_covs, y, scheme='ovo', m=2):
    """fit_covs: bands x trials x ch x ch (trace-normalised)."""
    return [core.fit_csp(c, y, m, scheme) for c in fit_covs]


def features(covs, filters):
    """covs: bands x trials x ch x ch -> trials x features."""
    return np.hstack([core.features_from_covs(c, w) for c, w in zip(covs, filters)])


def kappa_acc(y, p):
    acc = float(np.mean(y == p))
    return (acc - 0.25) / 0.75, acc


# ---------------------------------------------------------------- selection
def mi_select(X, y, k):
    return list(np.argsort(core.mutual_info(X, y))[::-1][:k])


def cv_folds(y, n_splits=5):
    return list(StratifiedKFold(n_splits, shuffle=True, random_state=SEED).split(np.zeros(len(y)), y))


# ---------------------------------------------------------------- evaluation
def train(d, cfg, idx=None):
    """Fit filters, selection and classifier on session-1 trials idx.

    Returns (filters, selected feature indices, model, details)."""
    idx = np.arange(len(d['ytr'])) if idx is None else np.asarray(idx)
    y = d['ytr'][idx]
    fit_covs = d['tr_scov'] if cfg.get('csp') == 'svcsp' else d['tr_ncov']
    filters = fit_filters(fit_covs[:, idx], y, cfg.get('scheme', 'ovo'), cfg.get('m', 2))
    Xtr = features(d['tr_cov'][:, idx], filters)
    details = {}
    if cfg.get('select', 'mi') != 'mi':
        raise NotImplementedError(
            "Only select='mi' is available in the public code. The wrapper-based "
            "feature selection module is withheld; see README ('What is withheld').")
    sel = mi_select(Xtr, y, cfg.get('k', 36))
    model = make_clf(cfg.get('clf', 'svm'), cfg.get('n_models', 10)).fit(Xtr[:, sel], y)
    return filters, sel, model, details


def cv_score(sbj, cfg, d=None, n_splits=5):
    """Cross-validated accuracy on session 1 only (no session-2 data used)."""
    d = d or cache.load(sbj, cfg.get('mode', 'fb'))
    accs = []
    for tr, va in cv_folds(d['ytr'], n_splits):
        filters, sel, model, _ = train(d, cfg, tr)
        X = features(d['tr_cov'][:, va], filters)[:, sel]
        accs.append(np.mean(model.predict(X) == d['ytr'][va]))
    return float(np.mean(accs))


def evaluate(sbj, cfg, d=None, return_details=False):
    d = d or cache.load(sbj, cfg.get('mode', 'fb'))
    filters, sel, model, details = train(d, cfg)
    k_fixed, a_fixed = kappa_acc(d['yte'], model.predict(features(d['te_cov_fixed'], filters)[:, sel]))
    ks = []
    for w in range(d['te_cov'].shape[0]):
        ks.append(kappa_acc(d['yte'], model.predict(features(d['te_cov'][w], filters)[:, sel]))[0])
    i = int(np.argmax(ks))
    res = {'kappa_max': ks[i], 't_max': 4.0 + cache.TEST_OFFSETS[i] / core.FS,
           'kappa_fixed': k_fixed, 'acc_fixed': a_fixed, 'kappa_curve': ks}
    res.update(details)
    return res


def run_configs(configs, workers=4, subjects=range(1, 10)):
    """configs: list of (name, cfg). Returns dict name -> list of per-subject results."""
    from concurrent.futures import ProcessPoolExecutor
    jobs = [(s, name, cfg) for name, cfg in configs for s in subjects]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        res = list(ex.map(_job, jobs))
    out = {name: [] for name, _ in configs}
    for (s, name, _), r in zip(jobs, res):
        out[name].append(r)
    return out


def _job(args):
    s, name, cfg = args
    return evaluate(s, cfg)


def _cv_job(args):
    s, name, cfg = args
    return cv_score(s, cfg)


def run_cv(configs, workers=4, subjects=range(1, 10)):
    """Session-1 CV accuracy: dict name -> list of per-subject accuracies."""
    from concurrent.futures import ProcessPoolExecutor
    jobs = [(s, name, cfg) for name, cfg in configs for s in subjects]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        res = list(ex.map(_cv_job, jobs))
    out = {name: [] for name, _ in configs}
    for (s, name, _), r in zip(jobs, res):
        out[name].append(r)
    return out


def report(results, key='kappa_max', baseline=None):
    from scipy.stats import wilcoxon
    lines = [f"{'config':30s}" + ''.join(f'  S{s} ' for s in range(1, 10)) + '  mean     p']
    base = None if baseline is None else np.array([r[key] for r in results[baseline]])
    for name, rs in results.items():
        ks = np.array([r[key] for r in rs])
        p = ''
        if base is not None and name != baseline:
            diff = ks - base
            p = f'{wilcoxon(ks, base).pvalue:6.3f}' if np.any(np.abs(diff) > 1e-12) else '   —  '
        lines.append(f'{name:30s}' + ''.join(f'{k:5.2f} ' for k in ks) + f'{ks.mean():6.3f} {p}')
    return '\n'.join(lines)
