"""Corrected versions of eight of the 87 new tasks (Section S4 of the supplement). Rows (subsample of at most 3000, seed 0) and minority class as in new_tasks.py; identifiers and copies of the label are removed, repeated units are kept together by a group label.
Four tasks are removed (REMOVED). Writes data/corrected_tasks.npz with X, y and g (unit; -1: no units). Run after new_tasks.py."""
import os, sys, numpy as np, pandas as pd, io, contextlib, warnings; warnings.filterwarnings('ignore')
import new_tasks as F, rdatasets
from sklearn.model_selection import train_test_split, StratifiedGroupKFold, StratifiedKFold
def R(p, i):
    with contextlib.redirect_stdout(io.StringIO()): return rdatasets.data(p, i)
raw = lambda n: pd.read_csv(os.path.join(F.RAW, n + '.tsv.gz'), sep='\t')
DROP = {'clean2': ['molecule_name', 'conformation_name'], 'collins': ['Text', 'Genre', 'Counter', 'Corpus'], 'biomed': ['Observation_number', 'Hospital_identification_number_for_blood_sample', 'Date_that_blood_sample_was_taken'], 'backache': ['id']}
GROUP = {'clean2': lambda: raw('clean2').molecule_name, 'biomed': lambda: raw('biomed').Hospital_identification_number_for_blood_sample, 'bacteria': lambda: R('MASS', 'bacteria').ID, 'covid_testing': lambda: R('medicaldata', 'covid_testing').subject_id, 'resume_names': lambda: R('openintro', 'resume').job_ad_id, 'nass_cds': lambda: R('DAAG', 'nassCDS').caseid}
FIX = ['clean2', 'collins', 'biomed', 'backache', 'bacteria', 'covid_testing', 'resume_names', 'nass_cds']; REMOVED = ['attrition', 'churn', 'analcatdata_creditscore', 'schizo']; CONSTRUCTED = ['nursery', 'balance_scale', 'tic_tac_toe', 'connect_4', 'hayes_roth']


def folds(y, g):
    """5 x 2 folds; with groups no unit occurs on both sides."""
    if g is None:
        return [(a, b) for i in range(5) for a, b in StratifiedKFold(2, shuffle=True, random_state=42 + i).split(y, y)]
    return [(a, b) for i in range(5) for a, b in StratifiedGroupKFold(2, shuffle=True, random_state=42 + i).split(y, y, g)]


if __name__ == '__main__':
    old = np.load(os.path.join(F.paths.DATA, 'new_tasks.npz')); out = {}; rows = []
    for n in FIX:
        X, y, src = F.frame(n); vc = y.value_counts(); ok = [k for k in sorted(vc.index, key=str) if vc[k] >= 20]; lab = min(ok, key=lambda k: vc[k]); t = (y == lab).to_numpy().astype(int); t = 1 - t if len(t) - t.sum() < t.sum() else t
        g = None
        if n in GROUP: g = pd.factorize(GROUP[n]().reset_index(drop=True))[0]; assert len(g) == len(t) and (g >= 0).all() or n == 'biomed', n; g = np.where(g < 0, g.max() + 1 + np.arange(len(g)), g)          # a missing number is a unit of its own
        A = F.encode(X.drop(columns=DROP.get(n, []))); i = np.arange(len(t))
        if len(t) > 3000: i = np.sort(train_test_split(np.arange(len(t)), train_size=3000, stratify=t, random_state=0)[0])
        A, t = A[i], t[i]; g = None if g is None else pd.factorize(g[i])[0]; A = A[:, [j for j in range(A.shape[1]) if len(np.unique(A[~np.isnan(A[:, j]), j])) > 1]]; assert (t == old[n + '__y']).all(), n
        out[n + '__X'], out[n + '__y'], out[n + '__g'] = A, t.astype(np.int8), (np.full(len(t), -1) if g is None else g).astype(np.int32); m = []
        for tr, te in folds(t, g):
            assert g is None or not set(g[tr]) & set(g[te]); S = StratifiedKFold(3, shuffle=True, random_state=0).split(t[tr], t[tr]) if g is None else StratifiedGroupKFold(3, shuffle=True, random_state=0).split(t[tr], t[tr], g[tr]); m.append((int(t[tr].sum()), int(t[te].sum()), min(int(t[tr][b].sum()) for _, b in S)))
        rows.append((n, old[n + '__X'].shape, A.shape, int(t.sum()), None if g is None else len(set(g)), None if g is None else len(set(g[t == 1])), 'N1 train/test', min(q[0] for q in m), min(q[1] for q in m), 'inner', min(q[2] for q in m)))
    for r in rows: print(r)
    np.savez_compressed(os.path.join(F.paths.DATA, 'corrected_tasks.npz'), **out); F.check('corrected_tasks.npz')
