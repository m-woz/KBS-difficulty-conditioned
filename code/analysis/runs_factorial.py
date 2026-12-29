"""Single-class runs by objects, steps and seed (block 'factorial'; needs block 'controls'). Usage: python runs_factorial.py      -> results/per_run/keel/factorial.csv.gz, one row per network, fold, cell, seed of the threshold and seed of the final model"""
from measures import *
import measures as V, pandas as pd
from joblib import Parallel, delayed


def job(f):
    z = np.load(f); d = f.split(os.sep)[-2]; fold, m = os.path.basename(f)[4:6], os.path.basename(f)[8:-4]; T, P, H = [], {}, {}; si, sf = [int(v) for v in z['steps']]
    for s in range(3):
        q = glob.glob(os.path.join(paths.STORE, 'preds', 'kbs2', d, 'fold' + fold, f'{m}__s{s}__*.npz')); assert len(q) == 1, (f, q); k = np.load(q[0]); y = k['y'].astype(int); T.append(V.thr(k['x_ytr'].astype(int), k['x_oof'].astype(float), 'G')); i = json.load(open(q[0].replace(os.sep + 'preds' + os.sep, os.sep + 'results' + os.sep)[:-4] + '.json'))['info']
        P['af', s], H['af', s] = k['p0'], (i['head_b'], i['head_w']); P['si', s], H['si', s] = z[f'p_si{s}'], z[f'h_si{s}']; src = lambda c, e: (z[f'p_{c}{s}'], z[f'h_{c}{s}']) if f'p_{c}{s}' in z.files else (P[e, s], H[e, s]); P['sf', s], H['sf', s] = src('sf', 'si'); P['ai', s], H['ai', s] = src('ai', 'af')
    R = []
    for c in ('si', 'sf', 'ai', 'af'):
        for j in range(3):
            b, w = H[c, j]; L, U = 1 / (1 + math.exp(w - b)), 1 / (1 + math.exp(-w - b))
            for i in range(3): a = V.at(y, P[c, j], T[i]); R.append(dict(dataset=d, fold=int(fold), method=m, cell=c, tseed=i, mseed=j, one=a['allpos'] + a['allneg'], out=float(T[i] <= L or T[i] > U), G=a['G'], L=L, w=float(w), steps_in=si, steps_full=sf, ntr=len(k['x_ytr'])))
    return R


if __name__ == '__main__':
    fs = [f for f in sorted(glob.glob(os.path.join(paths.STORE, 'preds', 'kbs6_w', '*', '*.npz'))) if not f.endswith('.tmp.npz')]; print(len(fs), 'files'); D = pd.DataFrame([r for q in Parallel(n_jobs=paths.JOBS)(delayed(job)(f) for f in fs) for r in q]); paths.save(D, 'keel', 'factorial')
