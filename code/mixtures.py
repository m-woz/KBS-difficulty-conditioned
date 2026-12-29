"""Mixtures with known class densities, first experiment (protocol label K7): does the estimated difficulty behave as the true one? Writes results/per_run/mixtures/first.csv.
Population part: minimiser of the weighted risk, score = log c(x) + logit u(x), u = balanced posterior, with the weights from the true balanced posterior, from the kernel estimate, or from the kernel estimate with the density gate; share of pairs ordered differently from u.
Network part: copies with equal weights and with weights from the true posterior, from the kernel estimate, with rounded multiplicities, with the gate, and shuffled; AUC, inversions, recall and false-positive rate at 0.5.
The functions of this file (densities, samples, weights) are used by all other scripts on mixtures. Usage: python mixtures.py"""
import os, time
import paths
import numpy as np, pandas as pd
import nets as L
from dataclasses import replace
from joblib import Parallel, delayed

GEN = dict(lam_sep=0.0, s_lo=0.005, s_hi=0.03, spread_sign=-1, spread_cap='target', cap_factor=1.5)
NEW = dict(alloc_round='none', batch_round='stochastic')
BASE = L.TrainConfig(min_steps=300, max_steps=3000)
SETTINGS = [(d, ir, mu) for d in (2, 5) for ir in (5, 20) for mu in (1.5, 2.5)]
REPS = 5
N_TR, N_TE = 2000, 20000


def logpdf_iso(X, mean, sd):
    d = X.shape[1]
    return -0.5 * (((X - mean) / sd) ** 2).sum(1) - d * np.log(sd) - 0.5 * d * np.log(2 * np.pi)


def model(d, mu):
    m1 = np.zeros(d); m1[0] = mu
    m2 = np.zeros(d); m2[0] = -0.5 * mu; m2[1] = 1.5
    return m1, m2


def logit_pbar(X, d, mu):
    m1, m2 = model(d, mu)
    l0 = logpdf_iso(X, np.zeros(d), 1.0)
    l1 = np.logaddexp(np.log(0.7) + logpdf_iso(X, m1, 0.7), np.log(0.3) + logpdf_iso(X, m2, 0.4))
    return l1 - l0


def sample(n, d, ir, mu, rng):
    n1 = int(round(n / (1 + ir))); n0 = n - n1
    m1, m2 = model(d, mu)
    X0 = rng.standard_normal((n0, d))
    main = rng.random(n1) < 0.7
    X1 = np.where(main[:, None], rng.standard_normal((n1, d)) * 0.7 + m1, rng.standard_normal((n1, d)) * 0.4 + m2)
    X = np.vstack([X0, X1]); y = np.r_[np.zeros(n0, int), np.ones(n1, int)]
    p = rng.permutation(n)
    return X[p], y[p]


def inversions(score, ref, rng, n_pairs=200000):
    i = rng.integers(len(ref), size=n_pairs); j = rng.integers(len(ref), size=n_pairs)
    keep = np.abs(ref[i] - ref[j]) > 1e-9
    i, j = i[keep], j[keep]
    return float(np.mean(np.sign(score[i] - score[j]) != np.sign(ref[i] - ref[j])))


def weight_from_margin(m, power=1.0, floor=0.05):
    return np.maximum((1 - np.clip(m, 0, None)) ** power, floor)


def one(setting, rep):
    d, ir, mu = setting
    rng = np.random.default_rng(1000 * rep + 17)
    Xtr, ytr = sample(N_TR, d, ir, mu, rng)
    Xte, yte = sample(N_TE, d, ir, mu, rng)
    mu_, sd_ = Xtr.mean(0), Xtr.std(0)
    Xs, Xts = (Xtr - mu_) / sd_, (Xte - mu_) / sd_
    lp_tr, lp_te = logit_pbar(Xtr, d, mu), logit_pbar(Xte, d, mu)
    pb_tr, pb_te = 1 / (1 + np.exp(-lp_tr)), 1 / (1 + np.exp(-lp_te))
    dm = L.DifficultyModel(L.DifficultyConfig()).fit(Xs, ytr)
    m_te, logmix_te = [a.cpu().numpy() for a in dm._margin(__import__('torch').as_tensor(Xts, dtype=__import__('torch').float32), loo=False)]
    gate_thr = np.quantile(dm.logmix_train, 0.01)
    ns = L.ns_types(Xs, ytr)
    true_arr = L.DiffArrays(2 * pb_tr - 1, 1 - np.clip(2 * pb_tr - 1, 0, None), 1 - np.abs(2 * pb_tr - 1), ns, np.zeros(len(ytr), bool))
    kde_nogate = L.DiffArrays(dm.m_train, dm.delta_tilde, dm.boundary_train, dm.ns_type, np.zeros(len(ytr), bool))
    kde_gate = L.DiffArrays.from_model(dm)
    rho = ytr.mean() / (1 - ytr.mean())
    rows = []
    # population minimiser of the weighted risk (Theorem 1 and its estimated versions)
    w_true_tr = weight_from_margin(2 * pb_tr[ytr == 1] - 1)
    for name, w_te, wbar in [
            ('pop: true pbar', weight_from_margin(2 * pb_te - 1), w_true_tr.mean()),
            ('pop: KDE', weight_from_margin(m_te), weight_from_margin(dm.m_train[ytr == 1]).mean()),
            ('pop: KDE + gate', np.where(logmix_te < gate_thr, 0.05, weight_from_margin(m_te)),
             kde_gate.allocation_weights(ytr)[0].mean())]:
        c = rho + (1 - rho) * w_te / wbar
        score = np.log(c) + lp_te
        rows.append(dict(variant=name, inv=inversions(score, pb_te, rng)))
    # networks
    cbar = rho + (1 - rho) / w_true_tr.mean()
    tstar = 1 / (1 + cbar)
    B = (pb_te > tstar) & (pb_te <= 0.5)
    variants = [('uniform', true_arr, dict(GEN, **NEW, alloc='uniform')),
                ('true pbar', true_arr, dict(GEN, **NEW)),
                ('true pbar, shuffled', true_arr, dict(GEN, **NEW, alloc='shuffled')),
                ('KDE', kde_nogate, dict(GEN, **NEW)),
                ('KDE + rounding', kde_nogate, dict(GEN, alloc_round='lr', batch_round='ceil')),
                ('KDE + rounding + gate', kde_gate, dict(GEN, alloc_round='lr', batch_round='ceil'))]
    for name, arr, cfg in variants:
        mdl = L.MVGenClassifier(replace(BASE, variant='iwbce', seed=rep, **cfg)).fit(Xs, ytr, arr)
        p = mdl.predict_proba(Xts)
        yh = p >= 0.5
        rows.append(dict(variant=name, auc=float(L.roc_auc_score(yte, p)), inv=inversions(p, pb_te, rng),
                         tpr=float(yh[yte == 1].mean()), fpr=float(yh[yte == 0].mean()),
                         tpr_B=float(yh[(yte == 1) & B].mean()) if ((yte == 1) & B).any() else np.nan,
                         fpr_B=float(yh[(yte == 0) & B].mean()) if ((yte == 0) & B).any() else np.nan,
                         frac_k0=float(np.mean(np.asarray(mdl.k_alloc) == 0))))
    for r in rows:
        r.update(d=d, ir=ir, mu=mu, rep=rep, tstar=tstar, P1B=float(B[yte == 1].mean()), P0B=float(B[yte == 0].mean()),
                 bayes_auc=float(L.roc_auc_score(yte, pb_te)))
    return rows


if __name__ == '__main__':
    import torch
    torch.set_num_threads(1)
    t0 = time.time()
    res = Parallel(n_jobs=paths.JOBS)(delayed(one)(s, r) for s in SETTINGS for r in range(REPS))
    df = pd.DataFrame([r for rr in res for r in rr])
    df.to_csv(os.path.join(paths.out('mixtures'), 'first.csv'), index=False)
    net = df[~df.variant.str.startswith('pop')].copy()
    base = net[net.variant == 'uniform'].set_index(['d', 'ir', 'mu', 'rep'])[['tpr', 'fpr', 'tpr_B', 'fpr_B', 'auc']]
    net = net.join(base, on=['d', 'ir', 'mu', 'rep'], rsuffix='_u')
    for m in ['tpr', 'fpr', 'tpr_B', 'fpr_B', 'auc']:
        net['d_' + m] = net[m] - net[m + '_u']
    net['exch'] = net['d_fpr'] - net['d_tpr']
    summ = net.groupby('variant')[['auc', 'inv', 'd_auc', 'd_tpr', 'd_fpr', 'exch', 'd_tpr_B', 'd_fpr_B', 'frac_k0']].mean()
    pop = df[df.variant.str.startswith('pop')].groupby('variant')['inv'].mean()
    print(summ.round(4).to_string()); print(pop.round(5).to_string())
    print('band B mass (mean):', df.groupby(['ir'])[['P1B', 'P0B']].mean().round(3).to_dict(), f'{time.time() - t0:.0f}s')
