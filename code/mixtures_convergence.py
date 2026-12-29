"""Mixtures with known class densities (protocol label K7b): does a network trained on N = 500 ... 32000 objects approach the minimiser of Theorem 1? Writes results/per_run/mixtures/convergence.csv and results/per_run/variance/closed_form.csv.
Copies with equal, difficulty, shuffled and reversed weights computed from the true balanced posterior; networks with and without unit-length normalisation; population values of the operating point from the known densities.
Second part: variance of the stochastic gradient for loss weights and for copies at fixed parameters, simulation against the closed form. Usage: python mixtures_convergence.py [all|conv|grad|time]"""
import os, sys, time, math
import paths
import numpy as np, pandas as pd
import torch, torch.nn.functional as F
import nets as L
import mixtures as S
from dataclasses import replace
from joblib import Parallel, delayed
from sklearn.isotonic import IsotonicRegression
SETTINGS = [(d, ir, mu) for d in (2, 5) for ir in (5, 20) for mu in (1.5, 2.5)]
SIZES, REPS, N_TE = (500, 2000, 8000, 32000), 5, 20000
BASE = L.TrainConfig(min_steps=300, max_steps=10000)
CFG = dict(S.GEN, **S.NEW)


def population(d, ir, mu, rng, n=400000):
    """Weights of the four allocations as functions of the balanced posterior, thresholds, and shifts against class weighting."""
    m1, m2 = S.model(d, mu)
    main = rng.random(n) < 0.7
    X1 = np.where(main[:, None], rng.standard_normal((n, d)) * 0.7 + m1, rng.standard_normal((n, d)) * 0.4 + m2)
    X0 = rng.standard_normal((n, d))
    u1, u0 = [1 / (1 + np.exp(-S.logit_pbar(X, d, mu))) for X in (X1, X0)]
    w = S.weight_from_margin(2 * u1 - 1); wbar = w.mean(); rho = 1 / ir
    out = {}
    cb = rho + (1 - rho) / wbar; ts = 1 / (1 + cb)
    out['delta'] = (((u1 > ts) & (u1 <= .5)).mean(), ((u0 > ts) & (u0 <= .5)).mean(), ts)
    # reversed: the largest weight goes to the easiest object; ties (all objects with u <= 1/2) share their average
    order = np.argsort(w, kind='stable'); rev = np.empty(n); rev[order] = np.sort(w)[::-1]
    hard = u1 <= .5
    wr = rev.copy(); wr[hard] = rev[hard].mean()
    o = np.argsort(u1); uu, ww = u1[o], np.maximum.accumulate(wr[o])
    c = lambda u: rho + (1 - rho) * np.interp(u, uu, ww) / wbar
    dec = lambda u: c(u) * u / (1 - u) > 1
    g = np.linspace(.5, .999, 5000); tr = g[np.argmax(dec(g))]
    out['reversed'] = (-((u1 > .5) & ~dec(u1)).mean(), -((u0 > .5) & ~dec(u0)).mean(), tr)
    out['shuffled'] = (0.0, 0.0, 0.5); out['uniform'] = (0.0, 0.0, 0.5)
    ess = wbar ** 2 / (w ** 2).mean()
    # population log-odds of the minimiser, log psi(u) = log c(u) + logit(u), for the four allocations
    cd = lambda u: rho + (1 - rho) * S.weight_from_margin(2 * u - 1) / wbar
    psi = {'uniform': lambda lp, u: lp, 'shuffled': lambda lp, u: lp, 'delta': lambda lp, u: np.log(cd(u)) + lp, 'reversed': lambda lp, u: np.log(c(u)) + lp}
    return out, float(wbar), float(ess), psi


def discord(sa, sb, y, rng, n=200000):
    """Positive-negative pairs ordered differently by the two models (ties count one half)."""
    i = rng.choice(np.flatnonzero(y == 1), n); j = rng.choice(np.flatnonzero(y == 0), n)
    return float(np.abs(np.sign(sa[i] - sa[j]) - np.sign(sb[i] - sb[j])).mean() / 2)


def one(setting, N, rep):
    torch.set_num_threads(1)
    d, ir, mu = setting; rng = np.random.default_rng(7919 * rep + N)
    Xtr, ytr = S.sample(N, d, ir, mu, rng); Xte, yte = S.sample(N_TE, d, ir, mu, rng)
    a, b = Xtr.mean(0), Xtr.std(0); Xs, Xts = (Xtr - a) / b, (Xte - a) / b
    pb = 1 / (1 + np.exp(-S.logit_pbar(Xtr, d, mu))); lpt = S.logit_pbar(Xte, d, mu); pbt = 1 / (1 + np.exp(-lpt))
    edges = np.arange(-4, 8.5, 1.0); bin_ = np.digitize(lpt, edges)
    arr = L.DiffArrays(2 * pb - 1, 1 - np.clip(2 * pb - 1, 0, None), 1 - np.abs(2 * pb - 1), np.zeros(N, np.int8), np.zeros(N, bool))
    pop, wbar, ess, psi = population(d, ir, mu, np.random.default_rng(1))
    rows = []
    for norm in (True, False):
        ref = None
        for name, al in [('uniform', 'uniform'), ('delta', 'delta'), ('shuffled', 'shuffled'), ('reversed', 'reverse')]:
            p = L.MVGenClassifier(replace(BASE, variant='iwbce', seed=rep, embed_norm=norm, **dict(CFG, alloc=al))).fit(Xs, ytr, arr).predict_proba(Xts).astype(float)
            m = L.binary_metrics(yte, p); lg = np.log(np.clip(p, 1e-12, 1 - 1e-12)); lg = lg - np.log(np.clip(1 - p, 1e-12, 1))
            if ref is None:                      # transport: monotone map from population to network log-odds and residuals of the uniform network
                ref = p; iso = IsotonicRegression(out_of_bounds='clip').fit(lpt, lg); res = lg - iso.predict(lpt)
            z = iso.predict(np.clip(psi[name](lpt, pbt), lpt.min(), lpt.max())) + res
            tm = L.binary_metrics(yte, 1 / (1 + np.exp(-z)))
            cur = {f'net_{b}': float(lg[bin_ == b].mean()) if (bin_ == b).sum() > 20 else np.nan for b in range(len(edges) + 1)}
            cur.update({f'pop_{b}': float(psi[name](lpt, pbt)[bin_ == b].mean()) if (bin_ == b).sum() > 20 else np.nan for b in range(len(edges) + 1)})
            rows.append(dict(d=d, ir=ir, mu=mu, N=N, rep=rep, norm=norm, alloc=name, auc=m['AUC'], ap=m['AP'], tpr=m['Recall'], fpr=1 - m['Specificity'],
                             disc=discord(p, ref, yte, rng), pop_tpr=pop[name][0], pop_fpr=pop[name][1], pop_t=pop[name][2], wbar=wbar, ess=ess,
                             bayes_auc=float(L.roc_auc_score(yte, pbt)), bayes_ap=float(L.average_precision_score(yte, pbt)),
                             tr_auc=tm['AUC'], tr_ap=tm['AP'], tr_tpr=tm['Recall'], tr_fpr=1 - tm['Specificity'], res_sd=float(res.std()), **cur))
    return rows


def grad_variance(ir, rep, N=1000, d=5, mu=1.5, b=128, m=4, n_mc=2000):
    """tr Var of the stochastic gradient of the fixed-normaliser loss for class-level weights, at two parameter states."""
    torch.set_num_threads(1)
    rng = np.random.default_rng(100 * rep + ir); X, y = S.sample(N, d, ir, mu, rng); X = (X - X.mean(0)) / X.std(0)
    N1 = int(y.sum()); N0 = N - N1; r = N0 / N1; p1, p0 = N1 / N, N0 / N; Gb = N0 - N1; x = b * Gb / (N * m); f = x - math.floor(x)
    D = 2 * b * p0; phi = (N - b) / (N - 1); out = []
    for state, steps in [('start', 1), ('trained', 1000)]:
        mdl = L.MVGenClassifier(L.TrainConfig(variant='wbce', seed=rep, loss_norm='fixed', min_steps=steps, max_steps=steps)).fit(X, y)
        net = mdl.net.eval(); ps = [q for n, q in net.named_parameters() if not n.startswith('gen')]
        Xt = torch.as_tensor(X, dtype=torch.float32); g = []
        for i in range(N):
            l = F.binary_cross_entropy_with_logits(net.logit(net.embed(Xt[i:i + 1])[1]), torch.tensor([float(y[i])]))
            g.append(torch.cat([t.reshape(-1) for t in torch.autograd.grad(l, ps)]).numpy())
        g = np.asarray(g, dtype=np.float32); K = (g @ g.T).astype(np.float64); del g; i1, i0 = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
        S1, S0 = np.diag(K)[i1].mean(), np.diag(K)[i0].mean(); mu1 = K[np.ix_(i1, i1)].mean(); mu0 = K[np.ix_(i0, i0)].mean(); c01 = K[np.ix_(i1, i0)].mean()
        full = lambda w: w ** 2 * p1 ** 2 * mu1 + 2 * w * p1 * p0 * c01 + p0 ** 2 * mu0
        vl = phi * b * (p1 * r ** 2 * S1 + p0 * S0 - full(r)) / D ** 2
        vc = (phi * b * (p1 * S1 + p0 * S0 - full(1.0)) + m ** 2 * (x * (S1 - mu1) + f * (1 - f) * mu1)) / D ** 2
        A = {'loss': np.zeros((n_mc, N)), 'copies': np.zeros((n_mc, N))}
        for t in range(n_mc):
            B = rng.choice(N, b, replace=False); A['loss'][t, B] = np.where(y[B] == 1, r, 1.0)
            B = rng.choice(N, b, replace=False); A['copies'][t, B] = 1.0
            np.add.at(A['copies'][t], rng.choice(i1, math.floor(x) + int(rng.random() < f)), m)
        mc = {}
        for k, a in A.items():
            a /= D; c = a - a.mean(0); mc[k] = float(np.einsum('ij,ij->', c @ K, c) / (n_mc - 1)); mc[k + '_mean'] = a.mean(0)
        dm = mc['loss_mean'] - mc['copies_mean']; e = np.where(y == 1, r, 1.0) / (2 * N0)
        out.append(dict(ir=ir, rep=rep, state=state, phi=phi, var_loss=vl, var_copies=vc, mc_loss=mc['loss'], mc_copies=mc['copies'], ratio=vl / vc, mc_ratio=mc['loss'] / mc['copies'],
                        ratio_minority=phi * r ** 2 / (phi + m * (r - 1)), mean_gap=float(np.sqrt(max(dm @ K @ dm, 0) / (e @ K @ e)))))
    return out


if __name__ == '__main__':
    t0 = time.time(); nj = paths.JOBS
    if len(sys.argv) > 1 and sys.argv[1] == 'time':
        for N in (2000,):
            t = time.time(); r = one((5, 20, 1.5), N, 0); print(N, f'{time.time() - t:.1f}s for 8 fits'); print(pd.DataFrame(r)[['norm', 'alloc', 'auc', 'ap', 'tpr', 'fpr', 'disc', 'pop_tpr', 'pop_fpr', 'tr_auc', 'tr_ap', 'tr_tpr', 'tr_fpr']].round(4).to_string())
        t = time.time(); print(pd.DataFrame(grad_variance(20, 0, n_mc=1000)).round(6).T.to_string(), f'{time.time() - t:.1f}s'); sys.exit()
    part = sys.argv[1] if len(sys.argv) > 1 else 'all'
    if part in ('grad', 'all'):
        res = [grad_variance(ir, r) for ir in (2, 3, 5, 10, 20, 40) for r in range(5)]
        pd.DataFrame([q for rr in res for q in rr]).to_csv(os.path.join(paths.out('variance'), 'closed_form.csv'), index=False)
    if part in ('conv', 'all'):
        TMP = paths.parts('mixtures_convergence')

        def cached(st, N, r):
            f = os.path.join(TMP, f'{st[0]}_{st[1]}_{st[2]}_{N}_{r}.pkl')
            if not os.path.exists(f): pd.DataFrame(one(st, N, r)).to_pickle(f)
            return f
        jobs = [(st, N, r) for r in range(REPS) for N in SIZES for st in SETTINGS]
        fs = Parallel(n_jobs=nj)(delayed(cached)(*j) for j in jobs)
        pd.concat([pd.read_pickle(f) for f in fs]).to_csv(os.path.join(paths.out('mixtures'), 'convergence.csv'), index=False)
    print(f'done {time.time() - t0:.0f}s')
