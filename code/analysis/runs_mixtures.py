"""Analysis of the stored logits of mixtures_logits.py. Usage: python runs_mixtures.py      -> results/per_run/mixtures/{totals,bins,parts,pairs}.csv
first(): sample A gives an isotonic map from the theoretical log-odds log psi_a(u) of the weights a to the network log-odds, one per network. Sample B: residuals on the logit scale, slopes, inversions between classes and contributions to AP by interval of u, and the
change of AP, AUC, recall and false-positive rate against equal weights predicted by own_none: map and residuals of the equal weights; own_res: map of the equal weights, residuals of the network itself; own_map: map of the network itself, residuals of the equal weights.
second(): contributions of the intervals of u to the change of AP (zero for empty intervals, the sum is checked for every network) and inversions by the intervals of both objects."""
from measures import *
import pandas as pd
from joblib import Parallel, delayed
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score, average_precision_score
AL, EDGES = ('uniform', 'delta', 'shuffled', 'reversed'), (.5, .75, .975)


def meas(y, h): return dict(ap=average_precision_score(y, h), auc=roc_auc_score(y, h), tpr=float((h[y == 1] >= 0).mean()), fpr=float((h[y == 0] >= 0).mean()))


def contrib(y, h):
    """Precision at the score of every minority object divided by their number (sums to AP without ties), and share of majority objects ranked at or above it."""
    pos, neg = np.sort(h[y == 1]), np.sort(h[y == 0]); s = h[y == 1]; tp = len(pos) - np.searchsorted(pos, s, side='left'); fp = len(neg) - np.searchsorted(neg, s, side='left')
    return tp / (tp + fp) / len(pos), fp / len(neg)


def first(f):
    d, ir, mu, N, rep = os.path.basename(f)[:-4].split('_'); z = np.load(f); key = dict(d=int(d), ir=int(ir), mu=float(mu), N=int(N), rep=int(rep)); y = z['yB'].astype(int); u = 1 / (1 + np.exp(-z['lB'].astype(float))); b = np.digitize(u, EDGES, right=True); T, B = [], []
    for norm in (1, 0):
        iso = {a: IsotonicRegression(out_of_bounds='clip').fit(z[f'psiA_{a}'].astype(float), z[f'hA_{a}_{norm}'].astype(float)) for a in AL}; h = {a: z[f'hB_{a}_{norm}'].astype(float) for a in AL}; psi = {a: z[f'psiB_{a}'].astype(float) for a in AL}
        res = {a: h[a] - iso[a].predict(psi[a]) for a in AL}; hu = meas(y, h['uniform']); cu, iu = contrib(y, h['uniform'])
        for a in AL:
            obs = meas(y, h[a]); pr = {'own_none': meas(y, iso['uniform'].predict(psi[a]) + res['uniform']), 'own_res': meas(y, iso['uniform'].predict(psi[a]) + res[a]), 'own_map': meas(y, iso[a].predict(psi[a]) + res['uniform'])}
            T.append(dict(key, norm=norm, alloc=a, **{m: obs[m] for m in obs}, **{'d_' + m: obs[m] - hu[m] for m in obs}, **{f'{k}_{m}': p[m] - hu[m] for k, p in pr.items() for m in p}, bayes_ap=average_precision_score(y, u), mid_sd=float(res[a][(b == 1) | (b == 2)].std())))
            c, i = contrib(y, h[a])
            for k in range(4):
                q = b == k; qp = q[y == 1]
                if q.sum() < 20: continue
                X = np.c_[np.ones(q.sum()), psi[a][q]]; sl = np.linalg.lstsq(X, h[a][q], rcond=None)[0][1]; sl_u = np.linalg.lstsq(np.c_[np.ones(q.sum()), z['lB'][q].astype(float)], h[a][q], rcond=None)[0][1]
                B.append(dict(key, norm=norm, alloc=a, bin=k, n=int(q.sum()), n1=int(qp.sum()), res_mean=float(res[a][q].mean()), res_sd=float(res[a][q].std()), bias=float((h[a][q] - psi[a][q]).mean()), slope_psi=float(sl), slope_u=float(sl_u), ap_part=float(c[qp].sum()), d_ap_part=float((c - cu)[qp].sum()),
                              inv=float(i[qp].mean()) if qp.any() else np.nan, d_inv=float((i - iu)[qp].mean()) if qp.any() else np.nan))
    return T, B


def prec(y, h):
    """Precision at the score of every minority object divided by the number of minority objects; ties are counted as in average precision."""
    pos, neg = np.sort(h[y == 1]), np.sort(h[y == 0]); s = h[y == 1]; tp = len(pos) - np.searchsorted(pos, s, side='left'); fp = len(neg) - np.searchsorted(neg, s, side='left'); return tp / (tp + fp) / len(pos)


def second(f):
    d, ir, mu, N, rep = os.path.basename(f)[:-4].split('_'); z = np.load(f); y = z['yB'].astype(int); u = 1 / (1 + np.exp(-z['lB'].astype(float))); b = np.digitize(u, EDGES, right=True); bp, bn = b[y == 1], b[y == 0]; P, Q = [], []; err = 0.
    for norm in (1, 0):
        H = {a: z[f'hB_{a}_{norm}'].astype(float) for a in AL}; c0 = prec(y, H['uniform']); ap0 = average_precision_score(y, H['uniform'])
        for a in AL:
            key = dict(d=int(d), ir=int(ir), mu=float(mu), N=int(N), rep=int(rep), norm=norm, alloc=a); c = prec(y, H[a]); ap = average_precision_score(y, H[a]); parts = [float((c - c0)[bp == k].sum()) for k in range(4)]; err = max(err, abs(sum(parts) - (ap - ap0)), abs(c.sum() - ap))
            P.append(dict(key, d_ap=ap - ap0, **{f'part{k}': parts[k] for k in range(4)}, **{f'n1_{k}': int((bp == k).sum()) for k in range(4)}, **{f'n0_{k}': int((bn == k).sum()) for k in range(4)}))
            hp, hn = H[a][y == 1], H[a][y == 0]; n1, n0 = len(hp), len(hn); tot = 0.
            for j in range(4):
                sn = np.sort(hn[bn == j])
                for k in range(4):
                    s = hp[bp == k]; w = (len(sn) - np.searchsorted(sn, s, side='left') + len(sn) - np.searchsorted(sn, s, side='right')).sum() / 2 if len(s) and len(sn) else 0.; tot += w; Q.append(dict(key, pos=k, neg=j, inv=float(w / (n1 * n0))))
            err = max(err, abs(1 - tot / (n1 * n0) - roc_auc_score(y, H[a])))
    return P, Q, err


if __name__ == '__main__':
    fs = [f for f in sorted(glob.glob(os.path.join(paths.parts('mixtures_logits'), '*.npz'))) if '.tmp' not in f]; print(len(fs), 'files (160 expected)'); R, Q = Parallel(n_jobs=paths.JOBS)(delayed(first)(f) for f in fs), Parallel(n_jobs=paths.JOBS)(delayed(second)(f) for f in fs)
    paths.save(pd.DataFrame([r for t, _ in R for r in t]), 'mixtures', 'totals.csv'); paths.save(pd.DataFrame([r for _, q in R for r in q]), 'mixtures', 'bins.csv')
    paths.save(pd.DataFrame([r for p, _, _ in Q for r in p]), 'mixtures', 'parts.csv'); paths.save(pd.DataFrame([r for _, q, _ in Q for r in q]), 'mixtures', 'pairs.csv'); print('largest error of a sum', max(r[2] for r in Q))
