"""Measures of every stored run: AUC, AP, and G-mean, F1, F0.5, F2, recall, false-positive rate and expected cost at 0.5, at transferred, own, pooled, rank-based and test-optimal thresholds.
Usage: python runs_metrics.py keel|independent [third]      -> results/per_run/<benchmark>/metrics.csv.gz (stores kbs and kbs2) or, with 'third', metrics_third.csv.gz (store kbs3)"""
import json, math
from measures import *
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score, average_precision_score
COSTS = [1, 2, 5, 10, 20, 50]
def ALL(m): return True
def NOT_LDAM(m): return m != 'LDAM-DRW'


def job(path, rec):
    z = npz(path)
    y = z['y'].astype(int); s = z['p0'].astype(float); oof = z['x_oof'].astype(float); ytr = z['x_ytr'].astype(int); inn = z['x_inner_te'].astype(float)
    r = dict(dataset=rec['dataset'], fold=rec['fold'], seed=rec['seed'], method=rec['method'], n1tr=int(ytr.sum()), ntr=len(ytr), n1te=int(y.sum()), nte=len(y))
    r['AUC'], r['AP'] = roc_auc_score(y, s), average_precision_score(y, s)
    a = at(y, s, .5); r.update({f'{k}@05': v for k, v in a.items()})
    tG = thr(ytr, oof, 'G'); r['tG'] = tG
    a = at(y, s, tG); r.update({f'{k}@tG': v for k, v in a.items()})
    lt = math.log(min(max(tG, 1e-12), 1 - 1e-12) / (1 - min(max(tG, 1e-12), 1 - 1e-12)))
    r['G@shrunk'] = at(y, s, 1 / (1 + math.exp(-lt / 2)))['G']
    a = at(y, inn.mean(0), tG); r['G@cross'] = a['G']; r['single@cross'] = a['allpos'] + a['allneg']
    q = float((oof >= tG).mean()); a = at(y, s, float(np.quantile(s, 1 - q)) if 0 < q < 1 else tG)
    r['q'] = q; r['G@rate'] = a['G']; r['single@rate'] = a['allpos'] + a['allneg']; r['rec@rate'], r['fpr@rate'] = a['rec'], a['fpr']
    a = at(y, s, thr(y, s, 'G')); r['G@oracle'] = a['G']; r['F1@oracleG'] = a['F1']; r['F1@oracleF'] = at(y, s, thr(y, s, 'F1'))['F1']
    for c in BETA: r[f'{c}@t{c}'] = at(y, s, thr(ytr, oof, c))[c]
    p1 = y.mean()
    for c in COSTS:
        a = at(y, s, thr(ytr, oof, 'cost', c)); r[f'NEC{c}'] = ((1 - p1) * a['fpr'] + c * p1 * (1 - a['rec'])) / min(1 - p1, c * p1)
    # no refit: every inner model with the threshold from its own held-out scores, and with the pooled threshold
    K = len(inn); fid = inner_folds(rec, z, ytr, K)
    own, pool, ownF, refF = [], [], [], []
    for k in range(K):
        own.append(at(y, inn[k], thr(ytr[fid == k], oof[fid == k], 'G'))); pool.append(at(y, inn[k], tG))
        ownF.append(at(y, inn[k], thr(ytr[fid == k], oof[fid == k], 'F1'))['F1'])
    r['G@own'] = np.mean([a['G'] for a in own]); r['single@own'] = np.mean([a['allpos'] + a['allneg'] for a in own]); r['F1@ownF'] = np.mean(ownF)
    r['G@pool'] = np.mean([a['G'] for a in pool]); r['single@pool'] = np.mean([a['allpos'] + a['allneg'] for a in pool])
    r['AUC_inner'] = np.mean([roc_auc_score(y, inn[k]) for k in range(K)]); r['G@oracle_inner'] = np.mean([at(y, inn[k], thr(y, inn[k], 'G'))['G'] for k in range(K)])
    # floor: how the threshold lies relative to the test scores; concentration of majority scores at the minimum
    lo, hi = oof.min(), oof.max()
    r.update(tmin=s.min(), tmax=s.max(), oofmin=lo, sat0=float((oof[ytr == 0] <= lo + .01 * (hi - lo)).mean()) if hi > lo else 1.0,
             above_floor=float((tG - lo) / (hi - lo)) if hi > lo else np.nan, floor_sd=float(np.std([oof[fid == k].min() for k in range(K)])))
    if 'x_heads' in z.files:
        i = rec['info']; sg = lambda v: 1 / (1 + np.exp(-v)); H = z['x_heads'][-K:]
        r.update(bound_lo=sg(i['head_b'] - i['head_w']), bound_hi=sg(i['head_b'] + i['head_w']), bound_lo_in=float(sg(H[:, 0] - H[:, 1]).mean()), w_norm=i['head_w'])
    if 'rows' in rec: r['dAUC_json'] = r['AUC'] - rec['rows'][0]['AUC']; r['dG_json'] = r['G@05'] - rec['rows'][0]['Gmean']; r['dGt_json'] = r['G@tG'] - rec['rows'][1]['Gmean']
    r['path'] = path
    return r


def one(f, keep):
    rec = json.load(open(f)); return job(f, rec) if rec.get('status') == 'ok' and keep(rec['method']) else None


if __name__ == '__main__':
    name = sys.argv[1]; first, second, third = {'keel': ('kbs', 'kbs2', 'kbs3'), 'independent': ('kbs_ind', 'kbs2_ind', 'kbs3_ind')}[name]; run = lambda store, keep: [r for r in Parallel(n_jobs=paths.JOBS, batch_size=64)(delayed(one)(f, keep) for f in result_files(store)) if r]
    if 'third' in sys.argv[2:]: D = pd.DataFrame(run(third, ALL))
    else:                                              # LDAM-DRW: the repetition in double precision counts
        D = pd.DataFrame(run(first, NOT_LDAM) + run(second, ALL)); D['single@tG'] = D['allpos@tG'] + D['allneg@tG']; D['single@05'] = D['allpos@05'] + D['allneg@05']; D.to_pickle(os.path.join(paths.parts('index'), name + '.pkl'))
    ok = D.tG.between(1e-6, 1 - 1e-6) & ~D.method.str.contains('RF')          # the quick measure of nets.py clips thresholds to this range; scores of forests are often equal to the threshold
    print('largest difference to the measures computed during training:', {**D[['dAUC_json', 'dG_json']].abs().max().to_dict(), 'dGt_json': float(D.dGt_json[ok].abs().max())})
    paths.save(D.drop(columns='path'), name, 'metrics_third' if 'third' in sys.argv[2:] else 'metrics')
