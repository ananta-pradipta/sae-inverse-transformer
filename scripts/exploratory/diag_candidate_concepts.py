"""Exploratory: dependence among candidate Study 2 concept proxies and context value of candidate targets.

Training period only (origins_train). No model, no validation or test rows.
"""
import warnings; warnings.filterwarnings('ignore')
import numpy as np, yaml
from scipy.stats import spearmanr
np.set_printoptions(precision=2, suppress=True, linewidth=200)
P = np.load('data/processed/main/prepared.npz', allow_pickle=True)
r = P['returns']; otr = P['origins_train']; inds = list(P['industries']); T, N = r.shape
groups = yaml.safe_load(open('configs/industry_groups.yaml'))
gid = -np.ones(N, int)
for g, (k, v) in enumerate(groups.items()):
    for name in v: gid[inds.index(name)] = g

def roll(fn, w):
    out = np.full((T, N), np.nan)
    for t in otr:
        out[t] = fn(r[t - w + 1:t + 1])
    return out
eps = 1e-12
T1 = roll(lambda x: np.sqrt((x ** 2).mean(0)), 20)
T2n = roll(lambda x: ((x ** 2) * (x < 0)).sum(0) / ((x ** 2).sum(0) + eps), 20)
T3n = roll(lambda x: (x ** 2).max(0) / ((x ** 2).sum(0) + eps), 20)
def ctx(x):
    m = (x.sum(1, keepdims=True) - x) / (N - 1)            # leave-one-out market, [w, N]
    xc, mc = x - x.mean(0), m - m.mean(0)
    beta = (xc * mc).sum(0) / ((mc ** 2).sum(0) + eps)
    corr = (xc * mc).sum(0) / np.sqrt((xc ** 2).sum(0) * (mc ** 2).sum(0) + eps)
    res = xc - beta * mc
    c = np.corrcoef(res.T); np.fill_diagonal(c, np.nan)
    c2 = np.full(N, np.nan)
    for i in range(N):
        if gid[i] >= 0:
            same = (gid == gid[i]); same[i] = False
            c2[i] = np.nanmean(c[i, same]) - np.nanmean(c[i, ~same & (np.arange(N) != i)])
    return beta, corr, c2
B = np.full((T, N), np.nan); R = B.copy(); C2 = B.copy()
for t in otr[::2]:
    B[t], R[t], C2[t] = ctx(r[t - 59:t + 1])
def ws(a, b):
    out = []
    for i in range(N):
        m = np.isfinite(a[:, i]) & np.isfinite(b[:, i])
        if m.sum() > 100: out.append(spearmanr(a[m, i], b[m, i])[0])
    return np.mean(out) if out else np.nan
names = ['T1 vol', 'T2 downside frac', 'T3 shock conc', 'C1 beta', 'C1 corr', 'C2 resid group']
A = [T1, T2n, T3n, B, R, C2]
print('mean within-industry Spearman, training period'); print(names)
print(np.array([[ws(a[otr], b[otr]) for b in A] for a in A]))

# context value of candidate 20-day targets: own-history versus market-history linear predictors (train fit, last 20% of train as holdout)
H = 20
def fwd(fn):
    out = np.full((T, N), np.nan)
    for t in otr[::5]:
        if t + H < T: out[t] = fn(r[t + 1:t + 1 + H])
    return out
def fcorr(x):
    m = (x.sum(1, keepdims=True) - x) / (N - 1); xc, mc = x - x.mean(0), m - m.mean(0)
    return (xc * mc).sum(0) / np.sqrt((xc ** 2).sum(0) * (mc ** 2).sum(0) + eps)
lv = lambda x: np.log(np.sqrt((x ** 2).mean(0)) + 1e-6)
Yvol = fwd(lv); Yrel = Yvol - np.nanmean(Yvol, 1, keepdims=True); Ycor = np.arctanh(np.clip(fwd(fcorr), -.999, .999))
own = [roll(lv, w) for w in (5, 20, 60)]
mkt = [np.repeat(np.nanmean(o, 1, keepdims=True), N, 1) for o in own]
pcor = [np.arctanh(np.clip(R, -.999, .999))]
cut = otr[int(.8 * len(otr))]
def r2(Y, feats):
    X = np.stack(feats + [np.ones((T, N))], -1); ok = np.isfinite(X).all(-1) & np.isfinite(Y)
    tr = ok.copy(); tr[cut:] = False; te = ok.copy(); te[:cut + H] = False
    w = np.linalg.lstsq(X[tr], Y[tr], rcond=None)[0]
    return 1 - ((Y[te] - X[te] @ w) ** 2).sum() / ((Y[te] - Y[tr].mean()) ** 2).sum()
print('\nholdout R2 (last fifth of training period), pooled linear predictors')
for nm, Y in [('20d log vol', Yvol), ('20d relative log vol', Yrel), ('20d corr with market (Fisher z)', Ycor)]:
    print(f'{nm:34s} own-vol history {r2(Y, own):.3f} | + market-vol history {r2(Y, own + mkt):.3f} | + past corr with market {r2(Y, own + mkt + pcor):.3f}')
