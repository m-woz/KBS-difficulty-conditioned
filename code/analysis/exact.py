"""Exact Wilcoxon signed-rank test: zero differences are dropped, tied absolute differences get mid-ranks, and the p-value is the share of all sign patterns that are at least as extreme."""
import numpy as np
from types import SimpleNamespace
from scipy.stats import rankdata


def wilcoxon(x, y=None, alternative='two-sided', tol=1e-12):
    v = np.asarray(x, float) - (0 if y is None else np.asarray(y, float)); v = v[np.isfinite(v)]; v = v[abs(v) > tol]; n = len(v)
    if n == 0: return SimpleNamespace(statistic=0.0, pvalue=1.0, n=0)
    a = np.abs(v); o = np.argsort(a); b = a[o].copy()                    # equal up to rounding error counts as a tie
    for i in range(1, n):
        if b[i] - b[i - 1] <= tol: b[i] = b[i - 1]
    a[o] = b; r = np.rint(2 * rankdata(a)).astype(int); w = int(r[v > 0].sum()); c = np.zeros(r.sum() + 1); c[0] = 1.0
    for k in r: c[k:] = c[k:] + c[:len(c) - k].copy()                    # number of sign patterns with a given (doubled) rank sum
    p = c / c.sum(); lo, hi = float(p[:w + 1].sum()), float(p[w:].sum()); q = {'less': lo, 'greater': hi, 'two-sided': min(1.0, 2 * min(lo, hi))}[alternative]
    return SimpleNamespace(statistic=w / 2, pvalue=min(q, 1.0), n=n)


if __name__ == '__main__':
    from scipy import stats
    import itertools
    rng = np.random.default_rng(0); err = 0
    for _ in range(200):
        n = rng.integers(3, 11); v = rng.integers(-4, 5, n).astype(float); u = v[v != 0]
        if len(u) == 0: continue
        rk = rankdata(abs(u)); S = np.array([np.dot(rk, s) for s in itertools.product((0, 1), repeat=len(u))]); w = rk[u > 0].sum()
        for alt, q in (('less', (S <= w + 1e-9).mean()), ('greater', (S >= w - 1e-9).mean())): err = max(err, abs(q - wilcoxon(v, alternative=alt).pvalue))
    v = rng.normal(.2, 1, 40); print('largest error against enumeration', err, '| against scipy without ties', max(abs(stats.wilcoxon(v, alternative=a, method='exact').pvalue - wilcoxon(v, alternative=a).pvalue) for a in ('less', 'greater', 'two-sided')))
    print([round(wilcoxon([-1.] * n, alternative='less').pvalue, 7) for n in (7, 6, 6, 4, 5)])
