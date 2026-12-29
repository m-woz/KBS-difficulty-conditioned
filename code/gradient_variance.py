"""Variance of the stochastic gradient of one step for loss weights and for m = 1, 4, 8 copies per drawn object (protocol label K11, E3). Usage: python gradient_variance.py bench|mix|test
bench: gradients of all training objects (dropout off) of networks trained for 100 and 1000 steps with the constant divisor, equal and difficulty weights, every training fold of the 56 KEEL datasets and the 23 independent tasks, seed 0; closed form of the Supplementary material. Writes results/per_run/variance/benchmarks.csv.gz.
mix: the same trace on mixtures (N = 1000) by simulation of complete steps with dropout off and on. Writes results/per_run/variance/mixtures.csv."""
import os, sys, math, time
import paths
import numpy as np, pandas as pd, torch, torch.nn.functional as F
import nets as L
from torch.func import functional_call, vmap, grad
from joblib import Parallel, delayed
CFG = dict(lam_sep=0.0, s_lo=0.005, s_hi=0.03, spread_sign=-1, spread_cap='target', cap_factor=1.5, alloc_round='none', batch_round='stochastic', loss_norm='fixed'); MS = (1, 4, 8)


class Net(torch.nn.Module):
    def __init__(self, net): super().__init__(); self.enc, self.proj, self.clf = net.enc, net.proj, net.clf
    def forward(self, x): return self.clf(F.normalize(self.proj(self.enc(x)), dim=-1)).squeeze(-1)


def per_object(net, X, y):
    """Yields the gradients of the cross-entropy of every object, dropout off. Chunks of at most 4 million numbers (wide datasets need much memory)."""
    m = Net(net).eval(); P = {k: v.detach() for k, v in m.named_parameters()}; chunk = max(4, min(256, 4_000_000 // sum(v.numel() for v in P.values())))
    f = vmap(grad(lambda p, x, t: F.binary_cross_entropy_with_logits(functional_call(m, p, (x.unsqueeze(0),)).squeeze(0), t)), in_dims=(None, 0, 0))
    for a in range(0, len(X), chunk):
        g = f(P, X[a:a + chunk], y[a:a + chunk]); yield a, torch.cat([v.reshape(v.shape[0], -1) for v in g.values()], 1).double()


def bench(ds, fold):
    torch.set_num_threads(1); torch.manual_seed(0); fd = L.load_fold(L.fold_cache_path(paths.STORE, ds, fold, L.DifficultyConfig())); y = np.asarray(fd.ytr).astype(int); N, N1 = len(y), int(y.sum()); G = N - 2 * N1
    if G <= 0: return []
    b = min(128, N); phi = (N - b) / (N - 1); X, t = torch.as_tensor(fd.Xtr, dtype=torch.float32), torch.as_tensor(y, dtype=torch.float32); rows = []; i1 = np.flatnonzero(y == 1)
    for al in ('uniform', 'delta'):
        for steps in (100, 1000):
            c = L.MVGenClassifier(L.TrainConfig(variant='iwbce', alloc=al, seed=fold, min_steps=steps, max_steps=steps, **CFG)).fit(fd.Xtr, y, fd.diff); p = np.zeros(N); p[i1] = np.asarray(c.k_alloc) / np.sum(c.k_alloc)
            om = torch.as_tensor(1 + G * p); pt = torch.as_tensor(p); A = dict(l2=0., n2=0., p2=0.); V_ = None
            for a, g in per_object(c.net, X, t):
                w, q = om[a:a + len(g)], pt[a:a + len(g)]; s2 = (g ** 2).sum(1); A['l2'] += float((w ** 2 * s2).sum()); A['n2'] += float(s2.sum()); A['p2'] += float((q * s2).sum()); v = torch.stack([w @ g, g.sum(0), q @ g]); V_ = v if V_ is None else V_ + v
            sq = (V_ ** 2).sum(1).numpy(); vl = phi * b * (A['l2'] / N - sq[0] / N ** 2); vn = phi * b * (A['n2'] / N - sq[1] / N ** 2); r = dict(dataset=ds, fold=fold, alloc=al, steps=steps, N=N, N1=N1, phi=phi, V_loss=vl, C1=A['p2'] - sq[2], mu1=sq[2], V_nat=vn)
            for m in MS: nu = b * G / (N * m); f = nu - math.floor(nu); r[f'V_{m}'] = vn + m * m * (nu * (A['p2'] - sq[2]) + f * (1 - f) * sq[2])
            rows.append(r)
    return rows


def mix(ir, rep, N=1000, d=5, mu=1.5, b=128, n_mc=1000):
    import mixtures as S
    torch.set_num_threads(1); rng = np.random.default_rng(100 * rep + ir); X, y = S.sample(N, d, ir, mu, rng); X = (X - X.mean(0)) / X.std(0); N1 = int(y.sum()); N0 = N - N1; G = N0 - N1; r = N0 / N1; i1 = np.flatnonzero(y == 1); D = 2 * b * N0 / N; Xt, yt = torch.as_tensor(X, dtype=torch.float32), torch.as_tensor(y, dtype=torch.float32); out = []
    for steps in (1, 100, 1000):
        net = L.MVGenClassifier(L.TrainConfig(variant='wbce', seed=rep, loss_norm='fixed', min_steps=steps, max_steps=steps)).fit(X, y).net; ps = [q for n, q in net.named_parameters() if not n.startswith('gen')]
        for drop in (False, True):
            net.train(drop); torch.manual_seed(rep)
            for mech in ('loss', 1, 4, 8):
                s = 0.; e2 = 0.
                for _ in range(n_mc):
                    B = torch.as_tensor(rng.choice(N, b, replace=False)); l = F.binary_cross_entropy_with_logits(net.logit(net.embed(Xt[B])[1]), yt[B], reduction='none')
                    if mech == 'loss': loss = (l * torch.where(yt[B] > .5, r, 1.)).sum() / D
                    else:
                        nu = b * G / (N * mech); M = math.floor(nu) + int(rng.random() < nu - math.floor(nu)); loss = l.sum()
                        if M: z = net.embed(Xt[torch.as_tensor(rng.choice(i1, M))])[1]; loss = loss + mech * F.binary_cross_entropy_with_logits(net.logit(z), torch.ones(M), reduction='sum')
                        loss = loss / D
                    g = torch.cat([q.reshape(-1) for q in torch.autograd.grad(loss, ps)]).double(); s = s + g; e2 += float(g @ g)
                out.append(dict(ir=ir, rep=rep, steps=steps, dropout=drop, mech=str(mech), var=(e2 / n_mc - float((s / n_mc) @ (s / n_mc))) * n_mc / (n_mc - 1)))
    return out


if __name__ == '__main__':
    t0 = time.time(); nj = paths.JOBS
    if sys.argv[1] == 'test': print(pd.DataFrame(bench('ecoli3', 0)).T.to_string(), f'{time.time() - t0:.1f}s'); t0 = time.time(); print(pd.DataFrame(mix(10, 0, n_mc=200)).to_string(), f'{time.time() - t0:.1f}s'); sys.exit()
    if sys.argv[1] == 'bench':
        import pipelines as P; K, I = P.keel(), P.independent(); P.prepare_folds({**K, **I}); ds = sorted(K) + sorted(I)

        def cached(d, k):                      # finished folds are kept, an interrupted run continues
            f = os.path.join(paths.parts('gradient_variance'), f'{L.safe_name(d)}_{k}.pkl')
            if not os.path.exists(f): pd.to_pickle(bench(d, k), f + '.tmp'); os.replace(f + '.tmp', f)
            return pd.read_pickle(f)
        R = Parallel(n_jobs=nj)(delayed(cached)(d, k) for d in ds for k in range(10)); pd.DataFrame([q for r in R for q in r]).to_csv(os.path.join(paths.out('variance'), 'benchmarks.csv.gz'), index=False)
    else:
        R = Parallel(n_jobs=nj)(delayed(mix)(ir, r) for ir in (2, 3, 5, 10, 20, 40) for r in range(5)); pd.DataFrame([q for r in R for q in r]).to_csv(os.path.join(paths.out('variance'), 'mixtures.csv'), index=False)
    print(f'done {time.time() - t0:.0f}s')
