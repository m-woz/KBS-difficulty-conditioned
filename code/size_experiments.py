"""Experiments on the number of objects, the number of training steps and the seed of the final model (56 KEEL datasets). Called by train.py.

first()      block 'size': thresholds from K = 3, 5 and 10 inner folds; five final models: (a) all objects, own number of steps, seed of the inner models; (b) as (a), another seed; (c) two thirds of the objects; (d) two thirds, another seed; (e) all objects, number of steps of the inner models.
factorial()  block 'factorial': objects (two thirds or all) x steps (of the inner models or own) for three seeds of the final model. Thresholds and the models with all objects and own steps come from block 'controls'.
Every job writes one NPZ file to work/store/preds/kbs5_f2 or work/store/preds/kbs6_w."""
import os, glob
import paths
import numpy as np
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedKFold, train_test_split
import nets as L, pipelines as P
FIRST, FACTORIAL = (os.path.join(paths.STORE, 'preds', q) for q in ('kbs5_f2', 'kbs6_w'))
count = lambda folder: len([f for f in glob.glob(os.path.join(folder, '*', '*.npz')) if not f.endswith('.tmp.npz')])
n_steps = lambda n: int(np.clip(P.BASE_CFG.epochs * int(np.ceil(n / P.BASE_CFG.batch)), P.BASE_CFG.min_steps, P.BASE_CFG.max_steps))


def save(out, r):
    os.makedirs(os.path.dirname(out), exist_ok=True); np.savez_compressed(out[:-4] + '.tmp.npz', **r); os.replace(out[:-4] + '.tmp.npz', out)


def first_job(name, fold, spec, folder=FIRST):
    out = os.path.join(folder, L.safe_name(name), f'fold{fold:02d}__{L.safe_name(spec.name)}.npz')
    if os.path.exists(out): return
    import torch; torch.set_num_threads(1); fd = L.load_fold(L.fold_cache_path(paths.STORE, name, fold, P.BASE_DIFF)); X, y, Z = fd.Xtr, fd.ytr, fd.Xte; n1 = int(y.sum()); r = dict(y=fd.yte.astype(np.int8), ytr=np.asarray(y).astype(np.int8))

    def net(Xa, ya, Xb, seed, steps=None):
        m, _ = L._fit_net(spec, Xa, ya, None, P.BASE_CFG, seed, None if steps is None else dict(min_steps=steps, max_steps=steps), P.BASE_DIFF); return m.predict_proba(Xb), m.head, m.steps
    st3 = None
    for k in (3, 5, 10):
        kk = min(k, n1); oof, te, H, S, fid = np.full(len(y), np.nan), [], [], [], np.full(len(y), -1, np.int8)
        for j, (a, b) in enumerate(StratifiedKFold(kk, shuffle=True, random_state=fold).split(X, y)):
            p, h, s = net(X[a], y[a], np.vstack([X[b], Z]), fold); oof[b] = p[:len(b)]; te.append(p[len(b):]); H.append(h); S.append(s); fid[b] = j
        r.update({f'oof{k}': oof, f'te{k}': np.array(te), f'heads{k}': np.array(H), f'fid{k}': fid, f'steps{k}': np.array(S)}); st3 = S[0] if k == 3 else st3
    sub = np.sort(train_test_split(np.arange(len(y)), train_size=2 / 3, stratify=y, random_state=fold)[0]); new = 500000 + fold
    for tag, a in (('a', (X, y, Z, fold)), ('b', (X, y, Z, new)), ('c', (X[sub], y[sub], Z, fold)), ('d', (X[sub], y[sub], Z, new)), ('e', (X, y, Z, fold, st3))): p, h, s = net(*a); r.update({f'p_{tag}': p, f'head_{tag}': np.array(h), f'steps_{tag}': s})
    save(out, r)


def factorial_job(name, fold, spec, folder=FACTORIAL):
    """Cells that coincide with another one (equal numbers of steps) are not trained twice."""
    out = os.path.join(folder, L.safe_name(name), f'fold{fold:02d}__{L.safe_name(spec.name)}.npz')
    if os.path.exists(out): return
    import torch; torch.set_num_threads(1); fd = L.load_fold(L.fold_cache_path(paths.STORE, name, fold, P.BASE_DIFF)); X, y, Z = fd.Xtr, np.asarray(fd.ytr), fd.Xte
    a0 = next(iter(StratifiedKFold(min(3, int(y.sum())), shuffle=True, random_state=fold).split(X, y)))[0]; si, sf = n_steps(len(a0)), n_steps(len(y)); r = dict(steps=np.array([si, sf]))
    for s in range(3):
        sub = np.sort(train_test_split(np.arange(len(y)), train_size=2 / 3, stratify=y, random_state=fold + 100 * s)[0]); cells = {'si': (sub, si)}
        if si != sf: cells.update(sf=(sub, sf), ai=(np.arange(len(y)), si))
        for c, (i, st) in cells.items(): m, _ = L._fit_net(spec, X[i], y[i], None, P.BASE_CFG, 1000 * s + fold, dict(min_steps=st, max_steps=st), P.BASE_DIFF); r[f'p_{c}{s}'] = m.predict_proba(Z); r[f'h_{c}{s}'] = np.array(m.head)
    save(out, r)


def _all(name, job, folder, data, folds, specs):
    P.prepare_folds(data, folds); J = sorted([(d, f, s) for d in data for f in folds for s in specs], key=lambda q: -len(data[q[0]][1])); stop = P.progress(name, lambda: count(folder), len(J))
    Parallel(n_jobs=paths.JOBS)(delayed(job)(*j) for j in J); stop.set(); P.log(f'[{name}] finished: {count(folder)} of {len(J)}')


def first(data, folds=range(10), specs=(P.NORM[0], P.NORM[3])): _all('kbs5_f2', first_job, FIRST, data, folds, specs)
def factorial(data, folds=range(10), specs=P.NORM): _all('kbs6_w', factorial_job, FACTORIAL, data, folds, specs)
