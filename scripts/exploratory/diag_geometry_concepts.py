"""Exploratory diagnostics on train and validation artefacts only (test untouched)."""
import numpy as np
from scipy.stats import spearmanr, rankdata
np.set_printoptions(precision=3, suppress=True, linewidth=200)
P = np.load('data/processed/main/prepared.npz', allow_pickle=True)
C = np.load('data/processed/main/concepts.npz')
ret, tgt = P['returns'], P['targets']
otr, ova = P['origins_train'], P['origins_val']
names = ['T1', 'T2', 'T3', 'C1', 'C2']

def within_spearman(a, b):
    out = []
    for i in range(a.shape[1]):
        m = np.isfinite(a[:, i]) & np.isfinite(b[:, i])
        if m.sum() > 50 and np.std(a[m, i]) > 0 and np.std(b[m, i]) > 0:
            out.append(spearmanr(a[m, i], b[m, i])[0])
    return float(np.mean(out))

print('== A. concept collinearity (mean within-industry Spearman), train / val')
for nm, o in [('train', otr), ('val', ova)]:
    M = np.array([[within_spearman(C[a][o], C[b][o]) for b in names] for a in names])
    print(nm); print(M)
    M2 = np.array([within_spearman(np.abs(C['T2'][o]), C[b][o]) for b in names]); print(' |T2| vs', M2)

print('== B. target variance decomposition (log target), share explained by the cross-sectional date mean')
for nm, o in [('train', otr), ('val', ova)]:
    y = np.log(tgt[o] + 1e-6); y = y - np.nanmean(y, 0)
    common = np.nanmean(y, 1, keepdims=True)
    print(nm, 'common share', 1 - np.nanvar(y - common) / np.nanvar(y))
    t1 = np.log(C['T1'][o] + 1e-6); t1 = t1 - np.nanmean(t1, 0); cm = np.nanmean(t1, 1, keepdims=True)
    print(nm, 'T1 common share', 1 - np.nanvar(t1 - cm) / np.nanvar(t1))

print('== C. how much of the iTransformer forecast is a function of own trailing volatility')
def rms(w):
    out = np.full_like(ret, np.nan)
    for t in range(w - 1, len(ret)):
        out[t] = np.sqrt(np.mean(ret[t - w + 1:t + 1] ** 2, 0))
    return out
R1, R5, R22, R60 = np.abs(ret), rms(5), rms(22), rms(60)
for seed in [42, 123, 456]:
    for kind in ['itransformer', 'mlp']:
        ptr = np.load(f'outputs/main/predictions/{kind}_seed{seed}__train.npy')
        pva = np.load(f'outputs/main/predictions/{kind}_seed{seed}__val.npy')
        def X(o, extra=False):
            cols = [R1[o], R5[o], R22[o], R60[o]]
            if extra:
                cols += [np.repeat(np.nanmean(c, 1, keepdims=True), 49, 1) for c in [R1[o], R5[o], R22[o]]]
            return np.stack(cols, -1).reshape(-1, len(cols))
        res = []
        for extra in [False, True]:
            A = np.c_[X(otr, extra), np.ones(len(otr) * 49)]; y = ptr.reshape(-1)
            m = np.isfinite(A).all(1) & np.isfinite(y)
            w = np.linalg.lstsq(A[m], y[m], rcond=None)[0]
            B = np.c_[X(ova, extra), np.ones(len(ova) * 49)]; yv = pva.reshape(-1)
            mv = np.isfinite(B).all(1) & np.isfinite(yv)
            res.append(1 - np.sum((yv[mv] - B[mv] @ w) ** 2) / np.sum((yv[mv] - yv[mv].mean()) ** 2))
        print(kind, seed, 'val R2 of prediction on own HAR terms: %.3f ; plus market-mean HAR terms: %.3f ; within-ind Spearman(pred, T1) %.3f'
              % (res[0], res[1], within_spearman(pva, C['T1'][ova])))

print('== D. activation geometry, seed 42 (PCA fitted on train rows)')
for kind, sites in [('itransformer', ['embedding', 'block1.post_attention', 'block1.output', 'block2.output', 'block3.output']), ('mlp', ['embedding', 'block1.output'])]:
    for s in sites:
        a = np.load(f'outputs/main/activations/{kind}_seed42/{s}__train.npy').reshape(-1, 128).astype(np.float64)
        v = np.load(f'outputs/main/activations/{kind}_seed42/{s}__val.npy').astype(np.float64)
        mu = a.mean(0); cov = np.cov((a - mu).T); ev, U = np.linalg.eigh(cov); ev, U = ev[::-1], U[:, ::-1]
        cum = np.cumsum(ev) / ev.sum(); pr = ev.sum() ** 2 / (ev ** 2).sum()
        n90, n99 = int(np.searchsorted(cum, .9) + 1), int(np.searchsorted(cum, .99) + 1)
        # share of token variance common to all 49 tokens on a date
        vc = v - mu; common = 1 - np.var(vc - vc.mean(1, keepdims=True)) / np.var(vc)
        z = (v - mu) @ U[:, :8]  # [T,49,8]
        cors = {c: max((abs(within_spearman(z[:, :, j], C[c][ova])), j) for j in range(8)) for c in names}
        # ridge probe: train -> val, per concept (rank-transformed target pooled within industry)
        Xtr = (a - mu); Xva = (v.reshape(-1, 128) - mu)
        pro = {}
        for c in names:
            ytr = C[c][otr]; yva = C[c][ova]
            ytr_s = (ytr - np.nanmean(ytr, 0)) / np.nanstd(ytr, 0)
            m = np.isfinite(ytr_s.reshape(-1))
            G = Xtr[m].T @ Xtr[m] + 1e-2 * m.sum() * np.eye(128) * np.trace(cov) / 128 * 1e-2
            w = np.linalg.solve(G, Xtr[m].T @ ytr_s.reshape(-1)[m])
            pro[c] = within_spearman((Xva @ w).reshape(yva.shape), yva)
        print(f'{kind:12s} {s:22s} PR={pr:5.1f} n90={n90:3d} n99={n99:3d} top1={cum[0]:.3f} top4={cum[3]:.3f} date-common={common:.3f}')
        print('     best of top-8 PCs |rho| (val):', {c: (round(x, 3), j) for c, (x, j) in cors.items()})
        print('     linear probe rho (val):       ', {c: round(x, 3) for c, x in pro.items()})
