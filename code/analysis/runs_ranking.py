"""Ranking and operating point of the pipelines with difficulty weights: (i) pairs of a minority and a majority object ordered differently by two pipelines against the disagreement between seeds of one pipeline, and agreement of the top k; (ii) shift of the
operating point predicted by Theorem 1 from the estimated posterior of every training fold against the shift of the networks; (iii) objects in the top k by the estimated posterior. Run after runs_metrics.py.
Usage: python runs_ranking.py keel|independent      -> results/per_run/<benchmark>/ranking.csv.gz"""
import itertools
from measures import *
import pandas as pd
from joblib import Parallel, delayed
import nets as L
EXP = sys.argv[1]; D = pd.read_pickle(os.path.join(paths.parts('index'), EXP + '.pkl'))      # written by runs_metrics.py
ALLOC = {'delta': 'iw-BCE(delta)', 'shuffled': 'iw-BCE(shuffled delta)', 'reversed': 'iw-BCE(reversed delta)', 'uniform': 'iw-BCE(uniform)'}
CON = [('iw-BCE(delta)', 'iw-BCE(uniform)'), ('iw-BCE(delta)', 'iw-BCE(shuffled delta)'), ('iw-BCE(delta)', 'iw-BCE(reversed delta)'), ('iw-BCE(uniform)', 'wBCE'),
       ('iw-BCE(delta)', 'iw-loss(delta)'), ('iw-BCE(delta)', 'RF (class weights)'), ('iw-BCE(delta) [no norm]', 'iw-BCE(reversed delta) [no norm]')]
MS = sorted({m for c in CON for m in c} & set(D.method))
CON = [c for c in CON if c[0] in MS and c[1] in MS]


def incl(s, k):
    """Membership in the top k; objects tied at the cut share the remaining places."""
    v = np.sort(s)[::-1][k - 1]; w = (s > v).astype(float); tie = s == v
    w[tie] = (k - w.sum()) / tie.sum(); return w


def one(ds, fold, g):
    P = {}
    for _, r in g.iterrows():
        z = npz(r.path)
        P[(r.method, r.seed)] = z['p0'].astype(float); y = z['y'].astype(int)
    k = int(y.sum()); sg = {}; top = {}
    for key, s in P.items():
        sg[key] = np.sign(s[y == 1][:, None] - s[y == 0][None, :]).astype(np.int8); top[key] = incl(s, k)
    dis = lambda a, b: float(np.abs(sg[a] - sg[b]).mean() / 2)
    agr = lambda a, b: float(np.minimum(top[a], top[b]).sum() / k)
    rows = []
    wi = {m: (np.mean([dis((m, a), (m, b)) for a, b in itertools.combinations((0, 1, 2), 2)]), np.mean([agr((m, a), (m, b)) for a, b in itertools.combinations((0, 1, 2), 2)])) for m in MS}
    for A, B in CON:
        bt = [(dis((A, a), (B, b)), agr((A, a), (B, b))) for a in range(3) for b in range(3) if a != b]
        fix = np.mean([((sg[(A, s)] - sg[(B, s)]).clip(0) / 2).mean() for s in range(3)]); brk = np.mean([((sg[(B, s)] - sg[(A, s)]).clip(0) / 2).mean() for s in range(3)])
        rows.append(dict(kind='pairs', a=A, b=B, dis_between=np.mean([x[0] for x in bt]), dis_within=(wi[A][0] + wi[B][0]) / 2, top_between=np.mean([x[1] for x in bt]), top_within=(wi[A][1] + wi[B][1]) / 2,
                         gained=fix, lost=brk))
    # ---- plug-in prediction from the estimated posterior and the allocation of this training fold
    fd = L.load_fold(L.fold_cache_path(paths.STORE, ds, fold, L.DifficultyConfig()))
    ytr = np.asarray(fd.ytr).astype(int); n1 = ytr.sum(); n0 = len(ytr) - n1; rho = n1 / n0
    w, gated = fd.diff.allocation_weights(ytr); mt = np.asarray(fd.diff.m_train)[ytr == 1]; u = (np.asarray(fd.m_test, float) + 1) / 2
    u = np.clip(u, 1e-9, 1 - 1e-9); m = 2 * u - 1
    od = np.argsort(w, kind='stable'); rev = np.empty(n1); rev[od] = np.sort(w)[::-1]
    ok = ~np.asarray(gated, bool); hard = ok & (mt <= 0); easy = ok & (mt > 0)
    rh = rev[hard].mean() if hard.any() else (rev[ok].min() if ok.any() else w.mean())
    if easy.any():
        o = np.argsort(mt[easy]); xs, ys = np.r_[0, mt[easy][o]], np.maximum.accumulate(np.r_[rh, rev[easy][o]])
    else: xs, ys = np.array([0., 1.]), np.array([rh, rh])
    W = {'delta': np.maximum(1 - np.clip(m, 0, None), .05), 'reversed': np.where(m <= 0, rh, np.interp(m, xs, ys)), 'uniform': np.full(len(u), w.mean())}
    pred = {a: (rho + (1 - rho) * W[a] / w.mean()) * u / (1 - u) > 1 for a in W}; pred['shuffled'] = pred['uniform']
    bands = np.digitize(u, [.25, .5, .75])
    for a, name in ALLOC.items():
        if (name, 0) not in P: continue
        ob = [P[(name, s)] >= .5 for s in range(3)]; tp = np.mean([top[(name, s)] for s in range(3)], 0)
        r = dict(kind='plugin', a=a, b='', pred_tpr=pred[a][y == 1].mean(), pred_fpr=pred[a][y == 0].mean(), obs_tpr=np.mean([o[y == 1].mean() for o in ob]), obs_fpr=np.mean([o[y == 0].mean() for o in ob]),
                 wbar=w.mean(), ess=w.sum() ** 2 / (w ** 2).sum() / n1, hard=(mt <= 0).mean())
        for b in range(4):
            q = (y == 1) & (bands == b); r[f'top_b{b}'] = tp[q].sum(); r[f'n1_b{b}'] = q.sum()
            r[f'pos1_b{b}'] = np.mean([o[q].sum() for o in ob]); q0 = (y == 0) & (bands == b); r[f'pos0_b{b}'] = np.mean([o[q0].sum() for o in ob]); r[f'n0_b{b}'] = q0.sum()
        rows.append(r)
    return [dict(dataset=ds, fold=fold, n1te=k, **r) for r in rows]


res = Parallel(n_jobs=paths.JOBS)(delayed(one)(ds, f, g) for (ds, f), g in D[D.method.isin(MS)].groupby(['dataset', 'fold']))
R = pd.DataFrame([x for r in res for x in r]); paths.save(R, EXP, 'ranking')
Q = R[R.kind == 'pairs'].groupby(['a', 'b', 'dataset'])[['dis_between', 'dis_within', 'top_between', 'top_within', 'gained', 'lost']].mean()
print(Q.groupby(['a', 'b']).mean().round(4).to_string())
G = R[R.kind == 'plugin'].groupby(['a', 'dataset'])[['pred_tpr', 'pred_fpr', 'obs_tpr', 'obs_fpr', 'wbar', 'ess', 'hard']].mean(); print(G.groupby('a').mean().round(4).to_string())
from scipy.stats import spearmanr
for a, b in [('delta', 'reversed'), ('delta', 'uniform'), ('reversed', 'uniform')]:
    d = G.loc[a] - G.loc[b]
    for v in ('tpr', 'fpr'): print(a, b, v, 'mean predicted %.4f observed %.4f' % (d['pred_' + v].mean(), d['obs_' + v].mean()), 'Spearman %.3f p1 %.2g' % (spearmanr(d['pred_' + v], d['obs_' + v])[0], spearmanr(d['pred_' + v], d['obs_' + v], alternative='greater')[1]))
