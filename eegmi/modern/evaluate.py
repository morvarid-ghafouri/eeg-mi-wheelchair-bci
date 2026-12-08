"""Honest session-to-session protocol.

For each subject: hyper-parameters (incl. the analysis window) are chosen by stratified
5-fold cross-validation on session T only; the selected model is refitted on all of T and
tested exactly once on session E. Kappa uses chance p_e = 0.25.
"""
import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_val_score


def kappa(acc, n_classes=4):
    pe = 1.0 / n_classes
    return (acc - pe) / (1 - pe)


def select_and_test(get_T, get_E, make_model, grid, windows, seed=0, n_splits=5):
    """get_T(window) -> (X, y); get_E(window) -> (X, y); make_model(**params) -> estimator.

    Returns dict(acc, kappa, cv_acc, params, window, y_true, y_pred)."""
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    best = (-1, None, None)
    for w in windows:
        X, y = get_T(w)
        for p in grid:
            s = cross_val_score(make_model(**p), X, y, cv=cv, scoring='accuracy').mean()
            if s > best[0] + 1e-12:
                best = (s, w, p)
    cv_acc, w, p = best
    X, y = get_T(w)
    model = make_model(**p).fit(X, y)
    Xe, ye = get_E(w)
    yp = model.predict(Xe)
    acc = float(np.mean(yp == ye))
    return dict(acc=acc, kappa=kappa(acc, len(np.unique(y))), cv_acc=float(cv_acc),
                params=p, window=w, y_true=ye, y_pred=yp)
