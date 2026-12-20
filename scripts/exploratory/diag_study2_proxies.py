"""Exploratory: dependence among the draft Study 2 concept proxies. Training period only; no model."""
import warnings; warnings.filterwarnings('ignore')
import numpy as np, yaml
from scipy.stats import spearmanr, rankdata
np.set_printoptions(precision=2, suppress=True, linewidth=200)
P = np.load('data/processed/main/prepared.npz', allow_pickle=True)
r = P['returns']; otr = P['origins_train'][::2]; inds = list(P['industries']); T, N = r.shape
groups = yaml.safe_load(open('configs/industry_groups.yaml'))
gid = -np.ones(N, int)
for g, v in enumerate(groups.values()):
    for name in v: gid[inds.index(name)] = g
eps = 1e-12
def roll(fn, w=20):
    out = np.full((T, N), np.nan)
    for t in otr: out[t] = fn(r[t - w + 1:t + 1])
    return out
L = roll(lambda x: np.log(np.sqrt((x ** 2).mean(0)) + 1e-8))          # own log volatility (T1 in logs)
T2 = roll(lambda x: ((x ** 2) * (x < 0)).sum(0) / ((x ** 2).sum(0) + eps))
T3 = roll(lambda x: (x ** 2).max(0) / ((x ** 2).sum(0) + eps))
C1 = (np.nansum(L, 1, keepdims=True) - L) / (N - 1)                   # leave-one-out market log volatility
C2 = np.full((T, N), np.nan)
for i in range(N):
    if gid[i] >= 0:
        same = (gid == gid[i]); same[i] = False; out = (gid != gid[i])
        C2[:, i] = L[:, same].mean(1) - L[:, out].mean(1)
REL = L - np.nanmean(L, 1, keepdims=True)                              # trailing relative log volatility
A = {'T1': L, 'T2': T2, 'T3': T3, 'C1 mkt vol': C1, 'C2 group vol': C2, 'trailing rel vol': REL}
def ws(a, b, ctrl=None):
    out = []
    for i in range(N):
        m = np.isfinite(a[:, i]) & np.isfinite(b[:, i])
        if m.sum() < 100: continue
        x, y = rankdata(a[m, i]), rankdata(b[m, i])
        if ctrl is not None:
            Z = np.c_[[rankdata(c[m, i]) for c in ctrl]].T; Z = np.c_[Z, np.ones(len(Z))]
            x = x - Z @ np.linalg.lstsq(Z, x, rcond=None)[0]; y = y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]
        out.append(np.corrcoef(x, y)[0, 1])
    return np.mean(out)
k = list(A)
print(k); print(np.array([[ws(A[a], A[b]) for b in k] for a in k]))
