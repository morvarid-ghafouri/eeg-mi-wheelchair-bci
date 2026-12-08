"""EEGNet with Euclidean alignment on the external datasets, with and without data augmentation.

    python -m experiments.external_deep <dataset> <variant> [shard] [n_shards] [threads]
variant: 'ea'  (EEGNet+EA, the v0.2 recipe: 300 epochs, AdamW 1e-3, cosine schedule, last epoch)
         'aug' (same + on-the-fly augmentation: random time shift of up to +-0.25 s, channel dropout
                p = 0.1, Gaussian noise 0.05 SD; a priori settings, nothing tuned)
Input: -0.5 to 4.0 s around the cue, band-pass 4-40 Hz, train/test blocks aligned separately.
CPU budget: for PhysioNet only the first 36 subjects (EEGMI_MAX_SUBJECTS=36) were run.
Writes cache/deep_ext/<dataset>_<variant>_S###.npz (acc, y_true, proba).
"""
import os
import sys

import numpy as np
import torch
from torch import nn

from eegmi.modern.align import euclidean_align
from eegmi.modern.external import FS, SUBJECTS, epochs

OUT = os.path.join('cache', 'deep_ext')


def augment(x, g, fs, max_shift=0.25, p_drop=0.1, noise=0.05):
    n, c, t = x.shape
    sh = torch.randint(-int(max_shift * fs), int(max_shift * fs) + 1, (n,), generator=g)
    x = torch.stack([torch.roll(x[i], int(sh[i]), -1) for i in range(n)])
    mask = (torch.rand(n, c, 1, generator=g) > p_drop).float()
    return x * mask + noise * torch.randn(x.shape, generator=g)


def run(ds, s, variant, seed=0, epochs_n=300, threads=2, classes=(0, 1, 2)):
    import braindecode.models as bm
    torch.manual_seed(seed); np.random.seed(seed); torch.set_num_threads(threads)
    X, y, tr, _ = epochs(ds, s, (-0.5, 4.0), (4.0, 40.0), classes)
    XT, XE = euclidean_align(X[tr]), euclidean_align(X[~tr])
    yT, yE = np.searchsorted(classes, y[tr]), np.searchsorted(classes, y[~tr])
    net = bm.EEGNet(n_chans=XT.shape[1], n_outputs=len(classes), n_times=XT.shape[2], sfreq=FS[ds])
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs_n)
    lossf = nn.CrossEntropyLoss()
    Xt, yt = torch.from_numpy(XT), torch.from_numpy(yT).long()
    g = torch.Generator().manual_seed(seed)
    for _ in range(epochs_n):
        net.train()
        perm = torch.randperm(len(Xt), generator=g)
        for i in range(0, len(Xt), 64):
            idx = perm[i:i + 64]
            xb = augment(Xt[idx], g, FS[ds]) if variant == 'aug' else Xt[idx]
            opt.zero_grad(); loss = lossf(net(xb), yt[idx]); loss.backward(); opt.step()
        sched.step()
    net.eval()
    with torch.no_grad():
        P = torch.softmax(net(torch.from_numpy(XE)), 1).numpy()
    return dict(acc=float(np.mean(P.argmax(1) == yE)), y_true=yE, proba=P)


if __name__ == '__main__':
    ds, variant = sys.argv[1], sys.argv[2]
    shard, n_sh = (int(sys.argv[3]), int(sys.argv[4])) if len(sys.argv) > 4 else (0, 1)
    threads = int(sys.argv[5]) if len(sys.argv) > 5 else 2
    os.makedirs(OUT, exist_ok=True)
    subs = SUBJECTS[ds][:int(os.environ['EEGMI_MAX_SUBJECTS'])] if os.environ.get('EEGMI_MAX_SUBJECTS') else SUBJECTS[ds]
    for s in subs[shard::n_sh]:
        f = os.path.join(OUT, f'{ds}_{variant}_S{s:03d}.npz')
        if os.path.exists(f):
            continue
        r = run(ds, s, variant, threads=threads)
        np.savez(f, **r)
        print(ds, variant, s, round(r['acc'], 3), flush=True)
