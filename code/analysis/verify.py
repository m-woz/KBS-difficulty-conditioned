"""Independent recomputation of a part of the tables with one row per run from the stored scores: plain loops and scikit-learn measures, none of the functions of measures.py. Needs work/store. Usage: python verify.py [STEP]      every STEP-th run (default 40)"""
import os, sys, json, glob, math
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import paths
import numpy as np, pandas as pd
from sklearn.metrics import recall_score, average_precision_score
STEP = int(sys.argv[1]) if len(sys.argv) > 1 else 40


def gm(y, h): return math.sqrt(recall_score(y, h, zero_division=0) * recall_score(1 - y, 1 - h, zero_division=0))


def best(y, s):
    u = sorted(set(s.tolist())); cuts = [u[0] - 1e-9] + [(a + b) / 2 for a, b in zip(u[:-1], u[1:])] + [u[-1] + 1e-9]; P, N = y.sum(), len(y) - y.sum()
    v = [math.sqrt((s[y == 1] >= c).sum() / P * (s[y == 0] < c).sum() / N) for c in cuts]; m = max(v); w = [c for c, q in zip(cuts, v) if q >= m - 1e-12]; return w[len(w) // 2]


one = lambda h: float(h.min() == h.max()); L = lambda b, w: 1 / (1 + math.exp(w - b)); scores = lambda f: np.load(f.replace(os.sep + 'results' + os.sep, os.sep + 'preds' + os.sep)[:-5] + '.npz')
for group, name, stores in (('keel', 'rules', ('kbs2', 'kbs3')), ('independent', 'rules', ('kbs2_ind', 'kbs3_ind')), ('new', 'rules', ('kbs5_new', 'kbs6_fix')), ('keel', 'rules_scale', ('kbs5',)), ('new', 'rules_scale', ('kbs6_scale',)), ('embeddings', 'rules', ('kbs5_emb',)), ('embeddings', 'rules_leaves', ('kbs6_leaf',))):
    if not os.path.exists(paths.table(group, name)): continue
    D = pd.read_csv(paths.table(group, name)).set_index(['dataset', 'fold', 'seed', 'method']).sort_index()
    for store in stores:
        fs = [f for f in sorted(glob.glob(os.path.join(paths.STORE, 'results', store, '*', '*', '*__s0__*.json'))) if '[fixed' in json.load(open(f))['method']][::STEP]; err = dict(A=0., B=0., one=0., AP=0., EB=0., XM1=0., XU1=0., XU=0.); n = 0
        for f in fs:
            r = json.load(open(f)); key = (r['dataset'], r['fold'], r['seed'], r['method'])
            if key not in D.index: continue
            q = D.loc[key]; Z = []
            for s in range(3): g = glob.glob(glob.escape(f.replace('__s0__', f'__s{s}__').rsplit('__', 1)[0]) + '__*.json'); assert len(g) == 1, g; Z.append(scores(g[0]))
            z = Z[0]; y = z['y'].astype(int); T = [best(c['x_ytr'].astype(int), c['x_oof'].astype(float)) for c in Z]; s, inn, t = z['p0'].astype(float), z['x_inner_te'].astype(float), T[0]; h = (s >= t).astype(int); vb = ((inn >= t).sum(0) >= 2).astype(int) if len(inn) == 3 else None
            up = lambda k, a, c: err.update({k: max(err[k], abs(a - q[c]))}); up('A', gm(y, h), 'A@G'); up('one', one(h), 'A1@G'); up('AP', average_precision_score(y, s), 'AP')
            if vb is not None:
                up('B', gm(y, vb), 'B@G')
                if 'no norm' not in r['method']: b, w = (r['info']['head_b'], r['info']['head_w']); up('EB', gm(y, vb if t <= L(b, w) or t > L(b, -w) else h), 'EB@G')
            X = {(i, j): (Z[j]['p0'].astype(float) >= T[i]).astype(int) for i in range(3) for j in range(3)}; up('XM1', np.mean([one(X[i, i]) for i in range(3)]), 'XM1@G'); up('XU1', np.mean([one(X[i, j]) for i, j in X if i != j]), 'XU1@G'); up('XU', np.mean([gm(y, X[i, j]) for i, j in X if i != j]), 'XU@G'); n += 1
        if n: print(f'{group}/{name} ({store}): {n} runs recomputed, largest differences', {k: float(f'{v:.1g}') for k, v in err.items()}, flush=True)
if os.path.exists(paths.table('keel', 'factorial')):
    D = pd.read_csv(paths.table('keel', 'factorial')).set_index(['dataset', 'fold', 'method', 'cell', 'tseed', 'mseed']).sort_index(); e1 = e2 = 0.; n = 0
    for p in sorted(q for q in glob.glob(os.path.join(paths.STORE, 'preds', 'kbs6_w', '*', '*.npz')) if not q.endswith('.tmp.npz'))[::STEP]:
        z = np.load(p); d, fold, m = p.split(os.sep)[-2], os.path.basename(p)[4:6], os.path.basename(p)[8:-4]; K = [np.load(glob.glob(glob.escape(os.path.join(paths.STORE, 'preds', 'kbs2', d, 'fold' + fold, f'{m}__s{s}__')) + '*.npz')[0]) for s in range(3)]; T = [best(k['x_ytr'].astype(int), k['x_oof'].astype(float)) for k in K]; y = K[0]['y'].astype(int)
        for c in ('si', 'ai', 'sf', 'af'):
            for j in range(3):
                v = f'p_{c}{j}'; s = z[v] if v in z.files else (z[f'p_si{j}'] if c in ('sf', 'si') else K[j]['p0'])
                for i in range(3): q = D.loc[(d, int(fold), m, c, i, j)]; h = (s.astype(float) >= T[i]).astype(int); e1, e2, n = max(e1, abs(one(h) - q['one'])), max(e2, abs(gm(y, h) - q['G'])), n + 1
    if n: print('keel/factorial:', n, 'cells recomputed, largest differences', e1, float(f'{e2:.1g}'))
