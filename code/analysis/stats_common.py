"""Definitions shared by all statistics: margins, families of datasets, exact signed-rank test, two one-sided tests, bootstrap intervals over families, Holm's correction; contrasts between threshold rules."""
import os, sys, json, math, re
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import paths
import numpy as np, pandas as pd
from scipy import stats
import exact
NUMBERS = os.path.join(paths.RESULTS, 'numbers')          # one JSON file per script; the tables and the text use only these files
MARGIN = {'AUC': .01, 'AP': .02, 'G@05': .02, 'F1@05': .02, 'G@tG': .02, 'F1@tG': .02, 'F1@tF1': .02, 'G@rate': .02, 'G@own': .02}
rng = np.random.default_rng(0)


def family(n):
    if n.startswith(('new:', 'fix:', 'emb:', 'leaf:')): return n          # one task per family by selection
    n = n.replace('ind:', '')
    f = {'car_good': 'car', 'car_vgood': 'car', 'cm1': 'nasa', 'kc1': 'nasa', 'pc1': 'nasa', 'hypothyroid': 'thyroid', 'new_thyroid1': 'thyroid'}
    if n in f: return f[n]
    for p in ('kddcup', 'winequality-red', 'winequality-white', 'page-blocks', 'kr-vs-k'):
        if n.startswith(p): return p
    return re.split(r'[-_0-9]', n)[0]


def tost(d, mg):
    n = len(d); se = d.std(ddof=1) / math.sqrt(n)
    return float(max(stats.t.sf((d.mean() + mg) / se, n - 1), stats.t.cdf((d.mean() - mg) / se, n - 1))) if se > 0 else 0.0


def summ(d, metric=None, alt='two-sided'):
    """d: Series over datasets. Dataset-level mean, d_z, W/T/L, Wilcoxon, t-based 90/95% CI, TOST; family-level mean with cluster bootstrap."""
    v = d.values.astype(float); n = len(v); sd = v.std(ddof=1); se = sd / math.sqrt(n)
    fm = d.groupby([family(x) for x in d.index]).mean(); k = len(fm); bs = fm.values[rng.integers(k, size=(4000, k))].mean(1)
    r = dict(n=n, nz=int((abs(v) > 1e-12).sum()), fam_nz=int((abs(fm) > 1e-12).sum()), d=float(v.mean()), dz=float(v.mean() / sd) if sd > 0 else 0.0, w=int((v > .005).sum()), t=int((abs(v) <= .005).sum()), l=int((v < -.005).sum()), pos=int((v > 0).sum()), neg=int((v < 0).sum()),
             p=float(exact.wilcoxon(v, alternative=alt).pvalue) if (abs(v) > 1e-12).any() else 1.0, ci90=[float(v.mean() - stats.t.ppf(.95, n - 1) * se), float(v.mean() + stats.t.ppf(.95, n - 1) * se)],
             ci95=[float(v.mean() - stats.t.ppf(.975, n - 1) * se), float(v.mean() + stats.t.ppf(.975, n - 1) * se)], fam=float(fm.mean()), fam_ci95=[float(q) for q in np.quantile(bs, [.025, .975])],
             fam_ci90=[float(q) for q in np.quantile(bs, [.05, .95])], nfam=k, fam_pos=int((fm > 0).sum()), fam_p=float(exact.wilcoxon(fm.values, alternative=alt).pvalue) if (abs(fm) > 1e-12).any() else 1.0,
             lofo=[float(min(fm.drop(f).mean() for f in fm.index)), float(max(fm.drop(f).mean() for f in fm.index))])
    if metric in MARGIN: r['tost'] = tost(v, MARGIN[metric]); r['margin'] = MARGIN[metric]
    if metric == 'AUC': r['tost_half'] = tost(v, .005)
    return r


def holm(rows, key='p'):
    p = np.array([r[key] for r in rows]); o = np.argsort(p); run = 0
    for k, i in enumerate(o): run = max(run, (len(p) - k) * p[i]); rows[i][key + '_holm'] = float(min(1, run))
    return rows


# ------------------------------------------------------------------ threshold rules: networks of the design (class or object weights in the loss or as copies)
MARGIN.update({'AP1': .01}); D, U, WB, IL = 'iw-BCE(delta)', 'iw-BCE(uniform)', 'wBCE', 'iw-loss(delta)'; FOUR = [WB, IL, U, D]; PAIRS = {'class': (U, WB), 'object': (D, IL)}
fx, fn, fs = (lambda m: m + ' [fixed]'), (lambda m: m + ' [fixed, no norm]'), (lambda m: m + ' [fixed, scale 2]'); 


def group(rows): return holm(rows)


def contrasts(X, tag, c, pairs, mg):
    return {f'{c}|{a}-{b}': group([dict(a=m, **summ(X[f'{a}@{c}'][tag(m)] - X[f'{b}@{c}'][tag(m)], mg)) for m in FOUR]) for a, b in pairs}


def rq3(X, c='F'):
    """P12: advantage of copies over weights, with and without normalisation, under the rules A, B, C, R, Rq."""
    o = {}
    for l, (a, b) in PAIRS.items():
        me = lambda r, t: X[f'{r}@{c}'][t(a)] - X[f'{r}@{c}'][t(b)]
        o[l] = dict(inter={r: summ(me(r, fx) - me(r, fn), 'F1@tF1') for r in 'ABCR'}, change={r: summ(me('A', fx) - me('A', fn) - me(r, fx) + me(r, fn), 'F1@tF1') for r in 'BCR'}, mech={r: summ(me(r, fx), 'F1@tF1') for r in ('A', 'B', 'C', 'R', 'Rq', 'Aq')}, mech_change={r: summ(me('A', fx) - me(r, fx), 'F1@tF1') for r in ('B', 'C', 'R', 'Rq', 'Aq')}, mech_none=summ(me('A', fn), 'F1@tF1'))
        o[l]['Rq_vs_R'], o[l]['Rq_vs_B'] = summ(me('R', fx) - me('Rq', fx), 'F1@tF1'), summ(me('Rq', fx) - me('B', fx), 'F1@tF1')
    mean = lambda f: sum(f(l) for l in PAIRS) / 2; g = lambda l, r: (X[f'{r}@{c}'][fx(PAIRS[l][0])] - X[f'{r}@{c}'][fx(PAIRS[l][1])]) - (X[f'{r}@{c}'][fn(PAIRS[l][0])] - X[f'{r}@{c}'][fn(PAIRS[l][1])])
    o['mean'] = {r: summ(mean(lambda l: g(l, 'A') - g(l, r)), 'F1@tF1') for r in 'BCR'}; o['mean_inter'] = {r: summ(mean(lambda l: g(l, r)), 'F1@tF1') for r in 'ABC'}; group([o[l]['inter']['A'] for l in PAIRS]); group([o[l]['change']['B'] for l in PAIRS]); return o


def means(X): return {m: {c: float(X[c][m].mean()) for c in X if m in X[c] and X[c][m].notna().any()} for m in X['AP'].columns}


def unstacked(J):
    """Mean over folds and seeds for every dataset: {column: table datasets x pipelines}."""
    num = [c for c in J.columns if c not in ('dataset', 'method', 'fold', 'seed')]; T = J.groupby(['method', 'dataset'])[num].mean(); return J, {c: T[c].unstack('method') for c in num}


def write(NUM, name):
    os.makedirs(NUMBERS, exist_ok=True); f = os.path.join(NUMBERS, name + '.json'); json.dump(NUM, open(f, 'w'), indent=1, default=lambda o: o.item() if hasattr(o, 'item') else str(o)); print('written:', os.path.relpath(f, paths.REPO), list(NUM), flush=True)
