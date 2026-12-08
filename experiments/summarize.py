"""Collect per-subject results, run statistics and draw figures.

    python -m experiments.summarize

Inputs : reports/tables/per_subject_classical.csv, cache/deep/*.npz, cache/pred_classical.pkl
Outputs: reports/tables/kappa_per_subject.csv, acc_per_subject.csv, summary_vs_fbcsp.csv
         reports/figures/kappa_per_subject.png, kappa_box.png, confusion_best.png
"""
import glob
import os
import pickle

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt   # noqa: E402
import numpy as np                # noqa: E402
import pandas as pd               # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402
from statsmodels.stats.multitest import multipletests  # noqa: E402

from eegmi.modern.evaluate import kappa  # noqa: E402

REF = 'FBCSP'
T, F = 'reports/tables', 'reports/figures'
DEEP_NAMES = {'none': '', 'ea': '+EA'}


def load():
    df = pd.read_csv(f'{T}/per_subject_classical.csv')[['subject', 'method', 'acc', 'kappa']]
    preds = pickle.load(open('cache/pred_classical.pkl', 'rb')) if os.path.exists('cache/pred_classical.pkl') else {}
    rows = []
    for f in sorted(glob.glob('cache/deep/*.npz')):
        model, align, seed, subj = os.path.basename(f)[:-4].split('_')
        z = np.load(f)
        m = model + DEEP_NAMES[align]
        rows.append(dict(subject=int(subj[1:]), method=m, seed=int(seed[1:]), acc=float(z['acc'])))
        preds[(int(subj[1:]), m)] = (z['y_true'], z['y_pred'])
    if rows:
        dd = pd.DataFrame(rows).groupby(['subject', 'method'], as_index=False)['acc'].mean()
        dd['kappa'] = kappa(dd['acc'])
        full = dd.groupby('method').subject.nunique()
        full.rename('n_subjects_finished').to_csv(f'{T}/deep_status.csv')
        if (full < 9).any():
            print('PENDING deep runs (excluded until all 9 subjects finish):', full[full < 9].to_dict())
        dd = dd[dd.method.isin(full[full == 9].index)]   # only methods finished for all subjects
        df = pd.concat([df, dd], ignore_index=True)
    return df, preds


def main():
    os.makedirs(T, exist_ok=True); os.makedirs(F, exist_ok=True)
    df, preds = load()
    K = df.pivot(index='subject', columns='method', values='kappa')
    A = df.pivot(index='subject', columns='method', values='acc')
    order = K.mean().sort_values(ascending=False).index
    K, A = K[order], A[order]
    Kt = pd.concat([K, K.mean().to_frame('mean').T, K.std().to_frame('sd').T])
    Kt.round(3).to_csv(f'{T}/kappa_per_subject.csv')
    pd.concat([A, A.mean().to_frame('mean').T]).round(4).to_csv(f'{T}/acc_per_subject.csv')
    rows = []
    for m in order:
        if m == REF:
            continue
        d = K[m] - K[REF]
        p = wilcoxon(K[m], K[REF], zero_method='wilcox', alternative='two-sided').pvalue if np.any(d != 0) else 1.0
        rows.append(dict(method=m, mean_kappa=K[m].mean(), sd=K[m].std(), mean_acc=A[m].mean(),
                         delta_vs_FBCSP=d.mean(), wins=int((d > 0).sum()), p_wilcoxon=p))
    S = pd.DataFrame(rows)
    S['p_holm'] = multipletests(S.p_wilcoxon, method='holm')[1]
    S = pd.concat([pd.DataFrame([dict(method=REF, mean_kappa=K[REF].mean(), sd=K[REF].std(), mean_acc=A[REF].mean())]), S])
    S.round(4).to_csv(f'{T}/summary_vs_fbcsp.csv', index=False)
    print(S.round(3).to_string(index=False))

    # figures
    fig, ax = plt.subplots(figsize=(12, 4.5))
    w = 0.8 / len(order)
    for i, m in enumerate(order):
        ax.bar(np.arange(9) + i * w, K[m], w, label=m)
    ax.set_xticks(np.arange(9) + 0.4 - w / 2); ax.set_xticklabels([f'A{s:02d}' for s in K.index])
    ax.set_ylabel("Cohen's kappa (session E)"); ax.axhline(0, color='k', lw=.5)
    ax.legend(ncol=4, fontsize=7); ax.set_title('BCI IV 2a, train T -> test E, per subject')
    fig.tight_layout(); fig.savefig(f'{F}/kappa_per_subject.png', dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.boxplot([K[m] for m in order], showmeans=True)
    for i, m in enumerate(order):
        ax.plot(np.full(9, i + 1) + np.random.default_rng(0).uniform(-.12, .12, 9), K[m], '.', color='gray')
    ax.set_xticks(range(1, len(order) + 1)); ax.set_xticklabels(order, rotation=40, ha='right', fontsize=8)
    ax.axhline(K[REF].mean(), ls='--', color='r', lw=.8, label='FBCSP mean')
    ax.set_ylabel("kappa"); ax.legend(); fig.tight_layout(); fig.savefig(f'{F}/kappa_box.png', dpi=150); plt.close(fig)

    best = order[0]
    cm = np.zeros((4, 4))
    for s in range(1, 10):
        yt, yp = preds[(s, best)]
        for a, b in zip(yt, yp):
            cm[a, b] += 1
    cm = cm / cm.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    ax.imshow(cm, cmap='Blues', vmin=0, vmax=1)
    labs = ['left', 'right', 'feet', 'tongue']
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f'{cm[i, j]:.2f}', ha='center', va='center', color='w' if cm[i, j] > .5 else 'k')
    ax.set_xticks(range(4)); ax.set_xticklabels(labs); ax.set_yticks(range(4)); ax.set_yticklabels(labs)
    ax.set_xlabel('predicted'); ax.set_ylabel('true'); ax.set_title(f'{best}, all subjects (E)')
    fig.tight_layout(); fig.savefig(f'{F}/confusion_best.png', dpi=150); plt.close(fig)


def alignment_figure():
    K = pd.read_csv(f'{T}/kappa_per_subject.csv', index_col=0).drop(index=['mean', 'sd'])
    pairs = [(a, b) for a, b in [('FBCSP', 'FBCSP+EA'), ('MDM', 'MDM+RA'), ('TS+LR', 'TS+LR+RA'),
                                 ('TS+SVM', 'TS+SVM+RA'), ('FB-TS+LR', 'FB-TS+LR+RA'),
                                 ('EEGNet', 'EEGNet+EA'), ('ShallowConvNet', 'ShallowConvNet+EA')]
             if a in K and b in K]
    rows = []
    fig, axs = plt.subplots(1, len(pairs), figsize=(2.6 * len(pairs), 2.9), sharex=True, sharey=True)
    for ax, (a, b) in zip(np.atleast_1d(axs), pairs):
        ax.plot([0, 1], [0, 1], 'k--', lw=.6); ax.plot(K[a], K[b], 'o')
        ax.set_title(f'{b}', fontsize=8); ax.set_xlabel(a, fontsize=8)
        d = K[b] - K[a]
        p = wilcoxon(K[b], K[a]).pvalue if np.any(d != 0) else 1.0
        rows.append(dict(base=a, aligned=b, mean_delta_kappa=d.mean(), improved=int((d > 0).sum()), p_wilcoxon=p))
    np.atleast_1d(axs)[0].set_ylabel('kappa with alignment')
    fig.tight_layout(); fig.savefig(f'{F}/alignment_effect.png', dpi=150); plt.close(fig)
    S = pd.DataFrame(rows); S['p_holm'] = multipletests(S.p_wilcoxon, method='holm')[1]
    S.round(4).to_csv(f'{T}/alignment_effect.csv', index=False); print(S.round(3).to_string(index=False))


def rest_table():
    f = f'{T}/per_subject_5class_rest.csv'
    if os.path.exists(f):
        d = pd.read_csv(f)
        S = d.groupby('method')[['acc', 'kappa', 'rest_recall', 'mi_called_rest']].agg(['mean', 'std'])
        S.columns = ['_'.join(c) for c in S.columns]
        S.sort_values('kappa_mean', ascending=False).round(3).to_csv(f'{T}/summary_5class_rest.csv')


if __name__ == '__main__':
    main()
    alignment_figure()
    rest_table()
