"""Mixtures with known class densities (protocol label K11, E4): the networks of mixtures_convergence.py are trained again with the same data and seeds, and their logits on two new samples A and B of 20000 objects are stored in work/parts/mixtures_logits.
analysis/runs_mixtures.py computes the compression of the log-odds, the residuals and the contributions to AP from them. Usage: python mixtures_logits.py [test]"""
import os, sys, time
import paths
import numpy as np, torch
import nets as L, mixtures as S, mixtures_convergence as B7
from dataclasses import replace
from joblib import Parallel, delayed
TMP = paths.parts('mixtures_logits'); AL = [('uniform', 'uniform'), ('delta', 'delta'), ('shuffled', 'shuffled'), ('reversed', 'reverse')]


def one(st, N, rep):
    f = os.path.join(TMP, f'{st[0]}_{st[1]}_{st[2]}_{N}_{rep}.npz')
    if os.path.exists(f): return f
    torch.set_num_threads(1); d, ir, mu = st; rng = np.random.default_rng(7919 * rep + N); Xtr, ytr = S.sample(N, d, ir, mu, rng); a, b = Xtr.mean(0), Xtr.std(0); Xs = (Xtr - a) / b
    r2 = np.random.default_rng(10 ** 6 + 7919 * rep + N); XA, yA = S.sample(20000, d, ir, mu, r2); XB, yB = S.sample(20000, d, ir, mu, r2); lA, lB = S.logit_pbar(XA, d, mu), S.logit_pbar(XB, d, mu); pb = 1 / (1 + np.exp(-S.logit_pbar(Xtr, d, mu)))
    arr = L.DiffArrays(2 * pb - 1, 1 - np.clip(2 * pb - 1, 0, None), 1 - np.abs(2 * pb - 1), np.zeros(N, np.int8), np.zeros(N, bool)); pop, wbar, ess, psi = B7.population(d, ir, mu, np.random.default_rng(1)); out = dict(lA=lA, lB=lB, yA=yA.astype(np.int8), yB=yB.astype(np.int8))
    sg = lambda v: 1 / (1 + np.exp(-v))
    for n, _ in AL: out['psiA_' + n], out['psiB_' + n] = psi[n](lA, sg(lA)), psi[n](lB, sg(lB))
    for norm in (True, False):
        for n, al in AL:
            c = L.MVGenClassifier(replace(B7.BASE, variant='iwbce', seed=rep, embed_norm=norm, **dict(B7.CFG, alloc=al))).fit(Xs, ytr, arr); c.net.eval()
            with torch.no_grad():
                for s, X in (('A', XA), ('B', XB)): out[f'h{s}_{n}_{int(norm)}'] = np.concatenate([c.net.logit(c.net.embed(torch.as_tensor((X[i:i + 4096] - a) / b, dtype=torch.float32))[1]).numpy() for i in range(0, len(X), 4096)]).astype(np.float32)
    np.savez_compressed(f + '.tmp.npz', **{k: (v.astype(np.float32) if v.dtype == np.float64 else v) for k, v in out.items()}); os.replace(f + '.tmp.npz', f); return f


if __name__ == '__main__':
    t0 = time.time()
    if sys.argv[1:] == ['test']: TMP = paths.parts('test'); print(one((5, 20, 1.5), 2000, 0), f'{time.time() - t0:.1f}s'); z = np.load(one((5, 20, 1.5), 2000, 0)); print({k: z[k].shape for k in z.files}); print(L.roc_auc_score(z['yB'], z['hB_delta_1']), L.roc_auc_score(z['yB'], z['lB'])); sys.exit()
    Parallel(n_jobs=paths.JOBS)(delayed(one)(st, N, r) for r in range(B7.REPS) for N in B7.SIZES for st in B7.SETTINGS); print(f'done {time.time() - t0:.0f}s')
