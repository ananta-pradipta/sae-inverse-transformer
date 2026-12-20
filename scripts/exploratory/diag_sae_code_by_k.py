"""Exploratory: concept information in SAE codes by K (train and validation only)."""
import sys, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, '.')
import numpy as np, torch
from scipy.stats import spearmanr
from src.train_sae import load_sae
P = np.load('data/processed/main/prepared.npz', allow_pickle=True); C = np.load('data/processed/main/concepts.npz')
otr, ova = P['origins_train'], P['origins_val']
def ws(a, b):
    out = []
    for i in range(a.shape[1]):
        m = np.isfinite(a[:, i]) & np.isfinite(b[:, i])
        if m.sum() > 50 and np.std(a[m, i]) > 0 and np.std(b[m, i]) > 0: out.append(spearmanr(a[m, i], b[m, i])[0])
        else: out.append(0.0)
    return float(np.mean(out))
def probe(Xtr, Xva, c):
    ytr = C[c][otr]; ytr = ((ytr - np.nanmean(ytr, 0)) / np.nanstd(ytr, 0)).reshape(-1); m = np.isfinite(ytr)
    mu = Xtr.mean(0); A = Xtr[m] - mu; d = A.shape[1]
    G = A.T @ A; G += 1e-3 * np.trace(G) / d * np.eye(d)
    w = np.linalg.solve(G, A.T @ ytr[m]); return ws(((Xva - mu) @ w).reshape(len(ova), 49), C[c][ova])
for site in ['embedding', 'block1.output', 'block3.output']:
    a = np.load(f'outputs/main/activations/itransformer_seed42/{site}__train.npy').reshape(-1, 128)
    v = np.load(f'outputs/main/activations/itransformer_seed42/{site}__val.npy').reshape(-1, 128)
    print('==', site, ' raw-activation probe:', {c: round(probe(a.astype(np.float64), v.astype(np.float64), c), 3) for c in ['T1', 'T2', 'T3', 'C1']})
    for tag in ['k4', 'k8', 'k16', 'k32']:
        sae = load_sae(f'outputs/main/checkpoints/sae/itransformer_seed42/{site}__{tag}.pt').eval()
        with torch.no_grad():
            ztr = sae.encode(torch.from_numpy(a)).numpy().astype(np.float64); zva = sae.encode(torch.from_numpy(v)).numpy().astype(np.float64)
        rate = (zva > 0).mean(0); elig = np.where((rate >= .01) & (rate <= .95))[0]
        row = {}
        for c in ['T1', 'T2', 'T3', 'C1']:
            # best single feature chosen on TRAIN rows, scored on validation (exploratory; avoids selecting on val)
            sc = [abs(ws(ztr[:, j].reshape(len(otr), 49)[::5], C[c][otr][::5])) for j in elig]
            j = elig[int(np.argmax(sc))]
            row[c] = (round(abs(ws(zva[:, j].reshape(len(ova), 49), C[c][ova])), 3), round(probe(ztr, zva, c), 3))
        W = sae.W_d.detach().numpy(); cs = np.abs(W.T @ W); np.fill_diagonal(cs, 0)
        print(f'  {tag:4s} alive={int((rate>0).sum()):3d} eligible={len(elig):3d} max-rate={rate.max():.2f} mean max decoder cos={cs.max(0).mean():.2f} | (best single feature, probe on all 512 latents):', row)
