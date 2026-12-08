"""Deep decoders (braindecode implementations) with a fixed, a-priori training recipe.

Because CV-tuning of deep networks is too costly on CPU, *no* hyper-parameter is tuned:
architecture defaults from braindecode (which follow the original papers), AdamW, cosine
learning-rate schedule, a fixed number of epochs and the model after the last epoch.
Session E is touched only once, for the final test.
"""
import numpy as np
import torch
from torch import nn

from .align import euclidean_align
from .data import get_epochs, FS

RECIPES = {  # name: (lr, weight_decay, epochs, batch)
    'EEGNet':          (1e-3, 0.0, 300, 64),
    'ShallowConvNet':  (6.25e-4, 0.0, 300, 64),
    'ATCNet':          (1e-3, 0.0, 150, 64),   # capped (CPU budget), EA input only
    'EEGConformer':    (2e-4, 1e-4, 250, 64),
}


def build(name, n_chans=22, n_outputs=4, n_times=1125):
    import braindecode.models as bm
    cls = {'EEGNet': bm.EEGNet, 'ShallowConvNet': bm.ShallowFBCSPNet,
           'ATCNet': bm.ATCNet, 'EEGConformer': bm.EEGConformer}[name]
    kw = dict(n_chans=n_chans, n_outputs=n_outputs, n_times=n_times, sfreq=FS)
    if name == 'ShallowConvNet':
        kw['final_conv_length'] = 'auto'
    return cls(**kw)


def load_xy(subject, align=None, tmin=-0.5, tmax=4.0, band=(4.0, 40.0)):
    XT, yT, _ = get_epochs(subject, 'T', tmin, tmax, band)
    XE, yE, _ = get_epochs(subject, 'E', tmin, tmax, band)
    if align == 'ea':
        XT, XE = euclidean_align(XT), euclidean_align(XE)
    else:  # common scaling estimated on T only
        sd = XT.transpose(1, 0, 2).reshape(XT.shape[1], -1).std(1)[None, :, None]
        XT, XE = XT / sd, XE / sd
    return XT.astype(np.float32), yT, XE.astype(np.float32), yE


def train_and_test(name, subject, align=None, seed=0, threads=4, verbose=False):
    torch.manual_seed(seed); np.random.seed(seed)
    torch.set_num_threads(threads)
    XT, yT, XE, yE = load_xy(subject, align)
    net = build(name, n_times=XT.shape[-1])
    lr, wd, epochs, bs = RECIPES[name]
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    lossf = nn.CrossEntropyLoss()
    Xt, yt = torch.from_numpy(XT), torch.from_numpy(yT).long()
    g = torch.Generator().manual_seed(seed)
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(Xt), generator=g)
        tot = 0.0
        for i in range(0, len(Xt), bs):
            idx = perm[i:i + bs]
            opt.zero_grad()
            loss = lossf(net(Xt[idx]), yt[idx])
            loss.backward(); opt.step(); tot += loss.item() * len(idx)
        sched.step()
        if verbose and (ep % 50 == 0 or ep == epochs - 1):
            print(f'  {name} A{subject:02d} ep{ep} loss={tot / len(Xt):.3f}', flush=True)
    net.eval()
    with torch.no_grad():
        P = torch.softmax(torch.cat([net(torch.from_numpy(XE[i:i + 64])) for i in range(0, len(XE), 64)]), 1).numpy()
        train_acc = float((torch.cat([net(Xt[i:i + 64]) for i in range(0, len(Xt), 64)]).argmax(1) == yt).float().mean())
    yp = P.argmax(1)
    return dict(y_true=yE, y_pred=yp, proba=P, train_acc=train_acc)
