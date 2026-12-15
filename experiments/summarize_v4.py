"""Summaries for v0.4: run-aware multiscale fusion (MSF) against the v0.3 references.

    python -m experiments.summarize_v4
Per dataset: mean accuracy / kappa; wins and two-sided Wilcoxon signed-rank tests on per-subject kappa of
each MSF variant against FBCSP, FB-TS+LR+RA and ENS-v3 (Holm over the five MSF variants, separately for
each reference), plus the paired effect of re-centering (MSF+RA vs MSF). IIIa (n = 3) is descriptive.
Writes reports/tables/v4/summary_<dataset>.csv
"""
import os

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

from experiments.summarize_v3 import _p

REFS = ('FBCSP', 'FB-TS+LR+RA', 'ENS-v3')
MSF = ('MSF-TS-1W', 'MSF-TS-EQ', 'MSF-TS', 'MSF', 'MSF+RA')


def tables(ds):
    m = pd.read_csv(f'reports/tables/v4/msf_{ds}.csv')
    if ds == '2a':
        c = pd.read_csv('reports/tables/per_subject_classical.csv')
        v3 = pd.read_csv('reports/tables/per_subject_v3_2a.csv')
        imp = pd.read_csv('reports/tables/per_subject_improve.csv')
        base = pd.concat([c, imp, v3])[['subject', 'method', 'acc', 'kappa']]
    else:
        tag = 'iiia_0123' if ds == 'iiia' else ds
        f = f'reports/tables/external/{tag}_per_subject.csv'
        if os.path.exists(f):
            base = pd.read_csv(f)[['subject', 'method', 'acc', 'kappa']]
        else:  # references not run yet (python -m experiments.external_benchmark iiia 1 0123): MSF rows only
            base = pd.DataFrame(columns=['subject', 'method', 'acc', 'kappa'])
    d = pd.concat([base, m[['subject', 'method', 'acc', 'kappa']]])
    K = d.pivot_table(index='subject', columns='method', values='kappa')
    A = d.pivot_table(index='subject', columns='method', values='acc')
    return K, A


def summarize(ds):
    K, A = tables(ds)
    keep = [r for r in REFS if r in K] + [m for m in MSF if m in K]
    if ds == '2a' and 'ENS+ (auto)' in K:
        keep.insert(3, 'ENS+ (auto)')
    rows = []
    tests = ds != 'iiia'
    ph = {}
    if tests:
        for r in REFS:
            p = [_p(K[m], K[r]) for m in MSF]
            ph[r] = dict(zip(MSF, zip(p, multipletests(p, method='holm')[1])))
    for m in keep:
        row = dict(dataset=ds, method=m, n=len(K), mean_acc=A[m].mean(), mean_kappa=K[m].mean())
        if m in MSF:
            for r in (r for r in REFS if r in K):
                row[f'delta_vs_{r}'] = K[m].mean() - K[r].mean()
                row[f'wins_vs_{r}'] = int((K[m] > K[r]).sum())
                if tests:
                    row[f'p_vs_{r}'], row[f'p_holm_vs_{r}'] = ph[r][m]
        rows.append(row)
    S = pd.DataFrame(rows).round(4)
    S.attrs['ra_effect'] = (K['MSF+RA'].mean() - K['MSF'].mean(), int((K['MSF+RA'] > K['MSF']).sum()),
                            _p(K['MSF+RA'], K['MSF']) if tests else np.nan)
    return S


if __name__ == '__main__':
    out = []
    for ds in ('2a', 'weibo', 'physionet', 'iiia'):
        if not os.path.exists(f'reports/tables/v4/msf_{ds}.csv'):
            continue
        S = summarize(ds)
        S.to_csv(f'reports/tables/v4/summary_{ds}.csv', index=False)
        d, w, p = S.attrs['ra_effect']
        print(f'== {ds} (n={int(S.n.iloc[0])}); RA effect on MSF: {d:+.3f}, {w} subjects better, p={p:.4f}')
        cols = [c for c in ('method', 'mean_acc', 'mean_kappa', 'wins_vs_FBCSP', 'p_holm_vs_FBCSP', 'delta_vs_FB-TS+LR+RA',
                            'p_holm_vs_FB-TS+LR+RA', 'delta_vs_ENS-v3', 'wins_vs_ENS-v3', 'p_holm_vs_ENS-v3') if c in S]
        print(S[cols].to_string(index=False))
