"""What the vote of the inner models consists of. A: common threshold, refitted model; B: common threshold, vote; C: own thresholds, vote; S: own thresholds exchanged between the inner models, vote; M: mean of the inner models at the common threshold;
R: vote of the three refitted seeds, each with its own transferred threshold; E: A, or C if the threshold lies outside the score bounds. Suffix @G or @F: threshold chosen for G-mean or F1; X1: single predicted class.
Usage: python runs_votes.py keel|independent      -> results/per_run/<benchmark>/votes.csv.gz"""
from measures import *
import measures as V, pandas as pd
from joblib import Parallel, delayed
EXPS = {'keel': ['kbs', 'kbs2', 'kbs3'], 'independent': ['kbs_ind', 'kbs2_ind', 'kbs3_ind']}


def cell(files, exp):
    """All seeds of one dataset, fold and pipeline."""
    D = []
    for path in files:
        rec = json.load(open(path))
        if rec.get('status') != 'ok' or (rec['method'] == 'LDAM-DRW' and exp in ('kbs', 'kbs_ind')): continue
        z = npz(path); D.append((rec, {k: z[k] for k in z.files}))
    if not D: return []
    D.sort(key=lambda q: q[0]['seed']); R = []; T0 = {'G': [], 'F': []}; S0 = []
    for rec, z in D:
        y, ytr = z['y'].astype(int), z['x_ytr'].astype(int); s, oof, inn = z['p0'].astype(float), z['x_oof'].astype(float), z['x_inner_te'].astype(float); K = len(inn); fid = inner_folds(rec, z, ytr, K)
        r = dict(dataset=rec['dataset'], fold=rec['fold'], seed=rec['seed'], method=rec['method'], K=K, n1tr=int(ytr.sum()), ntr=len(ytr)); i = rec['info'] if 'info' in rec else {}
        S0.append(s); heads = 'x_heads' in z and len(z['x_heads']) >= K and 'no norm' not in rec['method'] and rec['method'] != 'LDAM-DRW'
        for c, crit, m in (('G', 'G', 'G'), ('F', 'F1', 'F1')):
            put = lambda tag, a: r.update({f'{tag}@{c}': a[m], f'{tag}1@{c}': a['allpos'] + a['allneg']})
            t = V.thr(ytr, oof, crit); T0[c].append(t); tk = [V.thr(ytr[fid == k], oof[fid == k], crit) for k in range(K)]
            A = V.at(y, s, t); C = V.at(y, vote(inn, tk), .5); put('A', A); put('B', V.at(y, vote(inn, [t] * K), .5)); put('C', C)
            sh = [V.at(y, vote(inn, [tk[(k + j) % K] for k in range(K)]), .5) for j in range(1, K)]; put('S', {q: float(np.mean([a[q] for a in sh])) for q in (m, 'allpos', 'allneg')})
            pl = [V.at(y, inn[k], t) for k in range(K)]; put('M', {q: float(np.mean([a[q] for a in pl])) for q in (m, 'allpos', 'allneg')}); r[f'allposA@{c}'] = A['allpos']; r[f'spread@{c}'] = float(np.std(lg(np.clip(np.array(tk), 1e-6, 1 - 1e-6))))
            if heads:
                b0, w0 = i['head_b'], i['head_w']; L, U = 1 / (1 + math.exp(w0 - b0)), 1 / (1 + math.exp(-w0 - b0)); bad = t <= L or t > U; put('E', C if bad else A); r[f'flag@{c}'] = float(bad)
        if heads:
            kap = ((lg(s) - i['head_b']) / i['head_w'])[y == 0] + 1; r.update(near3=float((kap < 1e-3).mean()), near2=float((kap < 1e-2).mean()), near1=float((kap < .1).mean()), gapmed=float(np.median(kap)))
        R.append(r)
    if len(D) == 3:
        for c, m in (('G', 'G'), ('F', 'F1')):
            a = V.at(D[0][1]['y'].astype(int), vote(np.array(S0), T0[c]), .5)
            for r in R: r[f'R@{c}'] = a[m]; r[f'R1@{c}'] = a['allpos'] + a['allneg']
    return R


if __name__ == '__main__':
    name = sys.argv[1]; G = cells(EXPS[name], lambda e, rec: not (rec['method'] == 'LDAM-DRW' and e in ('kbs', 'kbs_ind')))
    D = pd.DataFrame([r for q in Parallel(n_jobs=paths.JOBS, batch_size=32)(delayed(cell)(v, k[0]) for k, v in G.items()) for r in q]); assert not D.duplicated(['dataset', 'fold', 'seed', 'method']).any(); paths.save(D, name, 'votes')
