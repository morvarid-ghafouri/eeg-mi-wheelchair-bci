"""Summaries for v0.3: external datasets and the new methods on 2a.

    python -m experiments.summarize_v3
For each dataset: mean accuracy/kappa per method, wins and two-sided Wilcoxon signed-rank tests on
per-subject kappa against FBCSP (Holm over all methods of that dataset) and, for the new methods, against
the best v0.2 single model FB-TS+LR+RA (Holm over the new methods).
Writes reports/tables/external/summary_<dataset>.csv, reports/tables/summary_v3_2a.csv and
reports/figures/external_kappa.png.
"""
import glob
import os

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests

NEW = ['FBCSP-DS', 'FBCSP-FDR', 'FBCSP-vote', 'XS-TS', 'CROP', 'ENS', 'ENS+XS', 'ENS-v3', 'EEGNet+EA', 'EEGNet+EA+AUG']


def _p(a, b):
    d = np.asarray(a) - np.asarray(b)
    return 1.0 if np.allclose(d, 0) else wilcoxon(a, b).pvalue


def summarize(K, A, ref='FBCSP', ref2='FB-TS+LR+RA'):
    ms = [m for m in K.columns if m != ref]
    p = [_p(K[m], K[ref]) for m in ms]
    ph = multipletests(p, method='holm')[1]
    new = [m for m in ms if m in NEW]
    p2 = {m: _p(K[m], K[ref2]) for m in new}
    ph2 = dict(zip(new, multipletests(list(p2.values()), method='holm')[1])) if new else {}
    rows = [dict(method=ref, n=len(K), mean_acc=A[ref].mean(), mean_kappa=K[ref].mean(), sd=K[ref].std())]
    for m, pp, hh in zip(ms, p, ph):
        rows.append(dict(method=m, n=len(K), mean_acc=A[m].mean(), mean_kappa=K[m].mean(), sd=K[m].std(),
                         delta_vs_FBCSP=K[m].mean() - K[ref].mean(), wins_vs_FBCSP=int((K[m] > K[ref]).sum()),
                         p_vs_FBCSP=pp, p_holm_vs_FBCSP=hh,
                         delta_vs_FBTSRA=(K[m].mean() - K[ref2].mean()) if m in new else np.nan,
                         wins_vs_FBTSRA=int((K[m] > K[ref2]).sum()) if m in new else np.nan,
                         p_vs_FBTSRA=p2.get(m, np.nan), p_holm_vs_FBTSRA=ph2.get(m, np.nan)))
    return pd.DataFrame(rows).sort_values('mean_kappa', ascending=False).round(4)


def deep_rows(ds, K, A, n_cls=3):
    for v, name in (('ea', 'EEGNet+EA'), ('aug', 'EEGNet+EA+AUG')):
        fs = {int(os.path.basename(f).split('_S')[1][:3]): f for f in glob.glob(f'cache/deep_ext/{ds}_{v}_S*.npz')}
        if set(K.index) <= set(fs):
            a = np.array([float(np.load(fs[s])['acc']) for s in K.index])
            A[name] = a; K[name] = (a - 1 / n_cls) / (1 - 1 / n_cls)


def deep_subset(ds, K, A, n_cls=3):
    """Deep runs that cover only part of the subjects (CPU cap): paired tests on that subset only."""
    have = {}
    for v, name in (('ea', 'EEGNet+EA'), ('aug', 'EEGNet+EA+AUG')):
        fs = {int(os.path.basename(f).split('_S')[1][:3]): f for f in glob.glob(f'cache/deep_ext/{ds}_{v}_S*.npz')}
        have[name] = fs
    common = sorted(set(K.index) & set(have['EEGNet+EA']) & set(have['EEGNet+EA+AUG']))
    if not common or len(common) == len(K):
        return
    Ks, As = K.loc[common].copy(), A.loc[common].copy()
    for name, fs in have.items():
        a = np.array([float(np.load(fs[s])['acc']) for s in common])
        As[name] = a; Ks[name] = (a - 1 / n_cls) / (1 - 1 / n_cls)
    keep = ['FBCSP', 'FBCSP+EA', 'TS+LR+RA', 'FB-TS+LR+RA', 'ENS-v3', 'EEGNet+EA', 'EEGNet+EA+AUG']
    S = summarize(Ks[keep], As[keep])
    S['p_AUG_vs_EA'] = _p(Ks['EEGNet+EA+AUG'], Ks['EEGNet+EA'])
    S.to_csv(f'reports/tables/external/summary_{ds}_deep_subset.csv', index=False)
    print(f'== {ds} deep subset (n={len(common)})'); print(S[['method', 'mean_acc', 'mean_kappa', 'wins_vs_FBCSP', 'p_holm_vs_FBCSP', 'p_AUG_vs_EA']].to_string(index=False))


if __name__ == '__main__':
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    os.makedirs('reports/figures', exist_ok=True)
    figs = []
    for f in sorted(glob.glob('reports/tables/external/*_per_subject.csv')):
        d = pd.read_csv(f); ds = os.path.basename(f).replace('_per_subject.csv', '')
        K = d.pivot(index='subject', columns='method', values='kappa')
        A = d.pivot(index='subject', columns='method', values='acc')
        if ds in ('weibo', 'physionet'):
            deep_subset(ds, K, A)
            deep_rows(ds, K, A)
        S = summarize(K, A); S.to_csv(f'reports/tables/external/summary_{ds}.csv', index=False)
        print(f'== {ds} (n={len(K)})'); print(S[['method', 'mean_acc', 'mean_kappa', 'wins_vs_FBCSP', 'p_holm_vs_FBCSP',
                                               'delta_vs_FBTSRA', 'p_holm_vs_FBTSRA']].to_string(index=False))
        figs.append((ds, K))
    f = 'reports/tables/per_subject_v3_2a.csv'
    if os.path.exists(f):
        v3 = pd.read_csv(f).pivot(index='subject', columns='method', values='kappa')
        c = pd.read_csv('reports/tables/per_subject_classical.csv')
        K = c.pivot(index='subject', columns='method', values='kappa')
        A = c.pivot(index='subject', columns='method', values='acc')
        imp = pd.read_csv('reports/tables/per_subject_improve.csv')
        for m in imp.method.unique():
            K[m] = imp[imp.method == m].set_index('subject').kappa
            A[m] = imp[imp.method == m].set_index('subject').acc
        Av3 = pd.read_csv(f).pivot(index='subject', columns='method', values='acc')
        for m in v3:
            K[m] = v3[m]; A[m] = Av3[m]
        S = summarize(K, A); S.to_csv('reports/tables/summary_v3_2a.csv', index=False)
        print('== bnci2014_001 (2a, T->E) with v0.3 methods'); print(S[['method', 'mean_acc', 'mean_kappa', 'wins_vs_FBCSP', 'p_holm_vs_FBCSP', 'delta_vs_FBTSRA', 'p_holm_vs_FBTSRA']].to_string(index=False))
    if figs:
        fig, axes = plt.subplots(1, len(figs), figsize=(6 * len(figs), 4.5), squeeze=False)
        for ax, (ds, K) in zip(axes[0], figs):
            order = K.mean().sort_values().index
            ax.boxplot([K[m].values for m in order], orientation="horizontal", tick_labels=list(order), showmeans=True)
            ax.axvline(K['FBCSP'].mean(), color='r', ls='--', lw=1)
            ax.set_title(f'{ds} (n = {len(K)})'); ax.set_xlabel('kappa (test block)')
        fig.tight_layout(); fig.savefig('reports/figures/external_kappa.png', dpi=130)
