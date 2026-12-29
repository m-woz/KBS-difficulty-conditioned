"""Thresholds, measures and votes (one definition for all analyses) and access to the stored runs."""
import os, sys, json, glob, math
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import paths
import numpy as np
from sklearn.model_selection import StratifiedKFold
BETA = {'F1': 1.0, 'F05': 0.5, 'F2': 2.0}
lg = lambda p: np.log(np.clip(p, 1e-12, 1)) - np.log(np.clip(1 - p, 1e-12, 1))
same = lambda v: v


def rates(y, s, cuts):
    pos, neg = np.sort(s[y == 1]), np.sort(s[y == 0])
    tp = len(pos) - np.searchsorted(pos, cuts, side='left'); fp = len(neg) - np.searchsorted(neg, cuts, side='left')
    return tp, fp, len(pos), len(neg)


def thr(y, s, crit, c=None):
    """Cut (predict minority if s >= cut) optimising the criterion; cuts are midpoints between distinct scores and one below / above
    the range; among equally good cuts the middle one is taken. 0.5 if there is a single class or a single score."""
    u = np.unique(s)
    if len(u) < 2 or y.min() == y.max(): return 0.5
    cuts = np.concatenate([[u[0] - 1e-9], (u[:-1] + u[1:]) / 2, [u[-1] + 1e-9]])
    tp, fp, n1, n0 = rates(y, s, cuts); tpr, fpr = tp / n1, fp / n0
    if crit == 'G': v = np.sqrt(tpr * (1 - fpr))
    elif crit == 'cost':
        p1 = n1 / len(y); v = -((1 - p1) * fpr + c * p1 * (1 - tpr))
    else:
        b2 = BETA[crit] ** 2; v = np.where(tp > 0, (1 + b2) * tp / np.maximum((1 + b2) * tp + b2 * (n1 - tp) + fp, 1e-12), 0)
    best = np.flatnonzero(v >= v.max() - 1e-12)
    return float(cuts[best[len(best) // 2]])


def at(y, s, t):
    """Measures of the predictions s >= t; allpos, allneg: all objects are assigned to one class."""
    tp, fp, n1, n0 = rates(y, s, np.array([t])); tp, fp = int(tp[0]), int(fp[0])
    rec, fpr = tp / n1, fp / n0; pr = tp / (tp + fp) if tp + fp else 0.0
    f = lambda b2: (1 + b2) * tp / ((1 + b2) * tp + b2 * (n1 - tp) + fp) if tp else 0.0
    return dict(G=math.sqrt(rec * (1 - fpr)), F1=f(1.0), F05=f(.25), F2=f(4.0), rec=rec, fpr=fpr, prec=pr, allpos=float(tp + fp == n1 + n0), allneg=float(tp + fp == 0))


def vote(S, T, f=lg):
    """Majority of the models (rows of S) with thresholds T; a tie of two models is decided by the mean distance on the scale f."""
    K = len(S); n = np.sum([S[k] >= T[k] for k in range(K)], 0)
    mg = np.mean([f(S[k]) - f(np.array([T[k]])) for k in range(K)], 0); return np.where(2 * n == K, mg >= 0, 2 * n > K).astype(float)


# ------------------------------------------------------------------ stored runs
def result_files(store): return sorted(glob.glob(os.path.join(paths.STORE, 'results', store, '*', '*', '*.json')))
def npz(path): return np.load(path.replace(os.sep + 'results' + os.sep, os.sep + 'preds' + os.sep)[:-5] + '.npz', allow_pickle=False)


def inner_folds(rec, z, ytr, K):
    """Number of the inner fold of every training object (stored from the third block on; recomputed for the first two)."""
    if 'x_fold_id' in (z.files if hasattr(z, 'files') else z): return z['x_fold_id'].astype(int)
    fid = np.full(len(ytr), -1)
    for k, (_, b) in enumerate(StratifiedKFold(K, shuffle=True, random_state=rec['fold']).split(ytr, ytr)): fid[b] = k
    return fid


def cells(stores, take=lambda exp, rec: True):
    """Files grouped by store, dataset, fold and pipeline (three seeds each)."""
    G = {}
    for e in stores:
        for f in result_files(e):
            rec = json.load(open(f))
            if rec.get('status') == 'ok' and take(e, rec): G.setdefault((e, rec['dataset'], rec['fold'], rec['method']), []).append(f)
    bad = [k for k, v in G.items() if len(v) != 3]
    if bad: raise SystemExit(f'{len(bad)} of {len(G)} cells do not have three seeds, e.g. {bad[:3]}; finish the training first')
    return G
