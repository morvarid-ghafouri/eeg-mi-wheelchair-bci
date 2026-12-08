"""Bar plot of per-subject kappa from a saved experiment result.

    python scripts/plot_kappa_subjects.py results/classifiers.npy [key] [out.png]

key: kappa_max (default) or kappa_fixed. Run an experiment from `experiments/` first.
"""
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

path = sys.argv[1]
key = sys.argv[2] if len(sys.argv) > 2 else 'kappa_max'
out = sys.argv[3] if len(sys.argv) > 3 else 'kappa_subjects.png'
res = np.load(path, allow_pickle=True).item()

names = list(res)
x = np.arange(9)
w = 0.8 / len(names)
fig, ax = plt.subplots(figsize=(8, 3.5))
for i, name in enumerate(names):
    ks = [r[key] for r in res[name]]
    ax.bar(x + i * w - 0.4 + w / 2, ks, w, label=f'{name} (mean {np.mean(ks):.2f})')
ax.set_xticks(x)
ax.set_xticklabels([f'S{s}' for s in range(1, 10)])
ax.set_ylabel("Cohen's kappa")
ax.set_ylim(0, 1)
ax.legend(fontsize=7, ncol=2, frameon=False)
fig.tight_layout()
fig.savefig(out, dpi=200)
print('saved', out)
