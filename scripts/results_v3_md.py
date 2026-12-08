"""Print markdown tables for the v0.3 section of RESULTS.md from the summary CSVs."""
import os
import pandas as pd

T = 'reports/tables'


def f(x, d=3):
    return '' if pd.isna(x) else (f'{x:.{d}f}' if isinstance(x, float) else str(x))


def p(x):
    return '' if pd.isna(x) else ('<0.001' if x < 0.001 else f'{x:.3f}')


def table(path, extra=True):
    S = pd.read_csv(path)
    cols = '| Method | n | Acc | κ | Δκ vs FBCSP | wins | p_Holm vs FBCSP |'
    if extra and 'delta_vs_FBTSRA' in S:
        cols += ' Δκ vs FB-TS+LR+RA | p_Holm vs FB-TS+LR+RA |'
    out = [cols, '|' + '---|' * (cols.count('|') - 1)]
    for _, r in S.iterrows():
        w = '' if pd.isna(r.get('wins_vs_FBCSP')) else f"{int(r['wins_vs_FBCSP'])}/{int(r['n'])}"
        line = (f"| {r['method']} | {int(r['n'])} | {f(r['mean_acc'])} | {f(r['mean_kappa'])} | "
                f"{f(r.get('delta_vs_FBCSP'))} | {w} | {p(r.get('p_holm_vs_FBCSP'))} |")
        if extra and 'delta_vs_FBTSRA' in S:
            line += f" {f(r.get('delta_vs_FBTSRA'))} | {p(r.get('p_holm_vs_FBTSRA'))} |"
        out.append(line)
    return '\n'.join(out)


if __name__ == '__main__':
    for name, path in [('Weibo2014', f'{T}/external/summary_weibo.csv'),
                       ('PhysioNet EEGMMIDB', f'{T}/external/summary_physionet.csv'),
                       ('PhysioNet deep subset', f'{T}/external/summary_physionet_deep_subset.csv'),
                       ('BCI IV 2a (v0.3 methods)', f'{T}/summary_v3_2a.csv')]:
        if os.path.exists(path):
            print(f'### {name}\n\n{table(path)}\n')
    for ds in ('weibo', 'physionet'):
        path = f'{T}/external/{ds}_rest_gating.csv'
        if os.path.exists(path):
            R = pd.read_csv(path).groupby('method')[['acc', 'kappa', 'rest_recall', 'false_activation', 'mi_as_rest']].mean()
            print(f'### Rest gating, {ds} (4 classes; mean over subjects)\n')
            print('| Decoder | Acc | κ | rest recall | false activation | MI→rest |\n|---|---|---|---|---|---|')
            for m, r in R.iterrows():
                print(f'| {m} | ' + ' | '.join(f'{v:.3f}' for v in r) + ' |')
            print()
