"""Threshold rules, first version: transferred threshold (raw), threshold on the cosine scale (q), rank-based (rate), own thresholds of the inner models, single (own) and with a vote (vote); criterion G-mean (@...) and F1 (F1F@...).
Usage: python runs_thresholds.py keel|independent      -> results/per_run/<benchmark>/thresholds.csv.gz"""
from measures import *
import measures as V, pandas as pd
from joblib import Parallel, delayed
EXPS = {'keel': ['kbs', 'kbs2', 'kbs3'], 'independent': ['kbs_ind', 'kbs2_ind', 'kbs3_ind']}


def job(path, exp):
    rec = json.load(open(path))
    if rec.get('status') != 'ok' or (rec['method'] == 'LDAM-DRW' and exp in ('kbs', 'kbs_ind')): return None
    z = npz(path)
    y, ytr = z['y'].astype(int), z['x_ytr'].astype(int); s, oof, inn = z['p0'].astype(float), z['x_oof'].astype(float), z['x_inner_te'].astype(float); K = len(inn); fid = inner_folds(rec, z, ytr, K)
    r = dict(dataset=rec['dataset'], fold=rec['fold'], seed=rec['seed'], method=rec['method'], exp=exp, K=K, n1tr=int(ytr.sum()), ntr=len(ytr))
    put = lambda tag, a, F: r.update({f'{m}@{tag}': a[m] for m in ('G', 'F1', 'rec', 'fpr', 'allpos', 'allneg')} if not F else {f'F1F@{tag}': a['F1'], f'singleF@{tag}': a['allpos'] + a['allneg']})
    heads = 'x_heads' in z.files and len(z['x_heads']) >= K and 'no norm' not in rec['method'] and rec['method'] != 'LDAM-DRW'
    if heads:
        H = z['x_heads'][-K:]; b0, w0 = rec['info']['head_b'], rec['info']['head_w']; qte = (lg(s) - b0) / w0; qoof = (lg(oof) - H[fid, 0]) / H[fid, 1]
        r.update(q_min_te=qte.min(), q_max_te=qte.max(), q_min_oof=qoof.min(), L=1 / (1 + math.exp(w0 - b0)), U=1 / (1 + math.exp(-w0 - b0)), near=float((qte[y == 0] < -.999).mean()))
    for F, crit in ((False, 'G'), (True, 'F1')):
        t = V.thr(ytr, oof, crit); put('raw', V.at(y, s, t), F)
        if not F: r['t_raw'] = t
        if heads:
            tq = V.thr(ytr, qoof, crit); put('q', V.at(y, qte, tq), F)
            if not F: r['t_q'] = tq
        q = float((oof >= t).mean()); put('rate', V.at(y, s, float(np.quantile(s, 1 - q)) if 0 < q < 1 else t), F)
        tk = [V.thr(ytr[fid == k], oof[fid == k], crit) for k in range(K)]; own = [V.at(y, inn[k], tk[k]) for k in range(K)]
        put('own', {m: float(np.mean([a[m] for a in own])) for m in ('G', 'F1', 'rec', 'fpr', 'allpos', 'allneg')}, F)
        n = np.sum([inn[k] >= tk[k] for k in range(K)], 0); mg = np.mean([lg(inn[k]) - lg(np.array([tk[k]])) for k in range(K)], 0)
        put('vote', V.at(y, np.where(2 * n == K, mg >= 0, 2 * n > K).astype(float), .5), F)
    put('oracle', V.at(y, s, V.thr(y, s, 'G')), False)
    return r


if __name__ == '__main__':
    name = sys.argv[1]; fs = [(f, e) for e in EXPS[name] for f in result_files(e)]; paths.save(pd.DataFrame([r for r in Parallel(n_jobs=paths.JOBS, batch_size=64)(delayed(job)(f, e) for f, e in fs) if r]), name, 'thresholds')
