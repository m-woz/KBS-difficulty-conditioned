"""Failures of the transferred threshold by the number of inner folds and by the final model (block 'size'). Usage: python runs_size.py      -> results/per_run/keel/size.csv.gz, one row per network, fold, K and final model"""
from measures import *
import measures as V, pandas as pd
from joblib import Parallel, delayed
lo = lambda h: 1 / (1 + math.exp(h[1] - h[0]))


def job(f):
    z = np.load(f); y, ytr = z['y'].astype(int), z['ytr'].astype(int); d = f.split(os.sep)[-2]; fold, m = os.path.basename(f)[4:6], os.path.basename(f)[8:-4]; R = []
    for K in (3, 5, 10):
        oof, te, H, fid = z[f'oof{K}'], z[f'te{K}'], z[f'heads{K}'], z[f'fid{K}']; k_ = len(te); t = V.thr(ytr, oof, 'G'); tk = [V.thr(ytr[fid == k], oof[fid == k], 'G') if ytr[fid == k].any() else t for k in range(k_)]
        base = dict(dataset=d, fold=int(fold), method=m, K=K, k=k_, n1tr=int(ytr.sum()), ntr=len(ytr), t=t, L_in=float(np.mean([lo(h) for h in H])), b_in=float(H[:, 0].mean()), w_in=float(H[:, 1].mean()), steps_in=float(z[f'steps{K}'].mean())); put = lambda tag, a, **q: R.append(dict(**base, model=tag, G=a['G'], one=a['allpos'] + a['allneg'], allpos=a['allpos'], **q))
        for tag in 'abcde': h = z[f'head_{tag}']; put(tag, V.at(y, z[f'p_{tag}'], t), L=lo(h), b=float(h[0]), w=float(h[1]), steps=int(z[f'steps_{tag}']), below=float(t <= lo(h)))
        A = [V.at(y, te[k], t) for k in range(k_)]; put('M', {q: float(np.mean([a[q] for a in A])) for q in ('G', 'allpos', 'allneg')}, below=float(np.mean([t <= lo(h) for h in H]))); put('B', V.at(y, vote(te, [t] * k_), .5)); put('C', V.at(y, vote(te, tk), .5))
    return R


if __name__ == '__main__':
    fs = [f for f in sorted(glob.glob(os.path.join(paths.STORE, 'preds', 'kbs5_f2', '*', '*.npz'))) if not f.endswith('.tmp.npz')]; print(len(fs), 'files'); D = pd.DataFrame([r for q in Parallel(n_jobs=paths.JOBS)(delayed(job)(f) for f in fs) for r in q]); paths.save(D, 'keel', 'size')
