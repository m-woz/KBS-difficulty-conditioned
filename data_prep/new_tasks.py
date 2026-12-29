"""New tasks from dataset families that occur neither in the 56 KEEL datasets nor in the 23 independent tasks.
The selection uses metadata only (source, documented response, class counts, number of features); no model is trained here.
Rules
 R1 sources: every classification dataset of PMLB; packaged real datasets with a documented categorical response in the R packages collected in `rdatasets`; two classical imbalanced sets (mammography, oil spill).
 R2 excluded: families of the KEEL datasets and of the independent tasks under any name; data from random generators or Boolean functions; repeated releases of the same data; count tables (rows are cells of a cross-tabulation).
 R3 one task per family. Binary response: the rarer class is the minority. Several classes: the smallest class with at least 20 objects against the rest (ties: first label).
 R4 kept if N >= 100, N1 >= 20, imbalance ratio >= 1.5 and at most 500 features after one-hot coding.
 R5 more than 3000 objects: stratified subsample of 3000 (seed 0), N1 >= 20 required afterwards.
 R6 categorical features one-hot coded (missing = own level, more than 30 levels dropped); missing numbers are left for the median imputation of the pipeline; identifiers and variables recorded after the outcome are dropped (listed below).
Writes data/new_tasks.npz (the 87 tasks as first selected) and data/candidates.csv (every candidate with the reason of its exclusion; the list used in the article is data_prep/candidates.csv)."""
import io, contextlib, urllib.request, warnings; warnings.filterwarnings('ignore')
from download import *
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
import rdatasets
USED = ['allbp', 'allhyper', 'allhypo', 'allrep', 'ann_thyroid', 'dis', 'hypothyroid', 'new_thyroid', 'adult', 'breast_cancer_wisconsin_diagnostic', 'breast_cancer_wisconsin_original', 'car_evaluation', 'credit_approval_germany',
        'dermatology', 'ecoli', 'glass2', 'haberman', 'heart_disease_cleveland', 'heart_disease_hungarian', 'heart_disease_va_long_beach', 'heart_disease_zurich', 'hepatitis', 'kddcup', 'krkopt', 'led24', 'led7', 'page_blocks', 'poker',
        'satimage', 'segmentation', 'shuttle', 'spect', 'spectf', 'vehicle', 'vowel', 'wine_quality_red', 'wine_quality_white', 'yeast']
GEN = ['Hill_Valley_with_noise', 'Hill_Valley_without_noise', 'corral', 'mofn_3_7_10', 'monk1', 'monk2', 'monk3', 'mux6', 'parity5', 'parity5+5', 'prnn_synth', 'ring', 'threeOf9', 'twonorm', 'waveform_21', 'waveform_40', 'xd6', 'banana']
COUNTS = ['analcatdata_germangss']      # rows are cells of a table, with a column of counts
DUP = {'mushroom': 'agaricus_lepiota', 'kr_vs_kp': 'chess', 'clean1': 'clean2', 'dna': 'splice', 'horse_colic_lesion_type': 'horse_colic_outcome', 'horse_colic_surgery': 'horse_colic_outcome', 'mfeat_fourier': 'mfeat_factors', 'mfeat_karhunen': 'mfeat_factors',
       'mfeat_morphological': 'mfeat_factors', 'mfeat_pixel': 'mfeat_factors', 'mfeat_zernike': 'mfeat_factors', 'analcatdata_cyyoung9302': 'analcatdata_cyyoung8092', 'analcatdata_boxing2': 'analcatdata_boxing1'}
R = {  # name: (package, item, response, minority label or None for the rule, dropped columns)
    'attrition': ('modeldata', 'attrition', 'Attrition', None, []), 'credit_data': ('modeldata', 'credit_data', 'Status', None, []), 'hpc_data': ('modeldata', 'hpc_data', 'class', None, []), 'leaf_flavia': ('modeldata', 'leaf_id_flavia', 'species', None, []),
    'lending_club': ('modeldata', 'lending_club', 'Class', None, []), 'taxi': ('modeldata', 'taxi', 'tip', None, []), 'cells': ('modeldata', 'cells', 'class', None, ['case']), 'ad_data': ('modeldata', 'ad_data', 'Class', None, []),
    'pd_speech': ('modeldata', 'pd_speech', 'class', None, []), 'hepatic_injury': ('modeldata', 'hepatic_injury_qsar', 'class', None, []), 'stackoverflow': ('modeldata', 'stackoverflow', 'Remote', None, []), 'scat': ('modeldata', 'scat', 'Species', None, []),
    'oj': ('ISLR', 'OJ', 'Purchase', None, []), 'hmda': ('AER', 'HMDA', 'deny', None, []), 'creditcard': ('AER', 'CreditCard', 'card', None, ['expenditure', 'share']), 'smokeban': ('AER', 'SmokeBan', 'smoker', None, []),
    'affairs': ('AER', 'Affairs', 'affairs', 'nonzero', []), 'resume_names': ('AER', 'ResumeNames', 'call', None, ['name']), 'health_insurance': ('AER', 'HealthInsurance', 'insurance', None, []), 'nass_cds': ('DAAG', 'nassCDS', 'dead', None, ['injSeverity', 'deploy', 'caseid', 'weight']),
    'head_injury': ('DAAG', 'headInjury', 'clinically.important.brain.injury', None, []), 'monica': ('DAAG', 'monica', 'outcome', None, []), 'leafshape': ('DAAG', 'leafshape', 'arch', None, []), 'frogs': ('DAAG', 'frogs', 'pres.abs', None, []),
    'birthwt': ('MASS', 'birthwt', 'low', None, ['bwt']), 'bacteria': ('MASS', 'bacteria', 'y', None, ['ID']), 'email': ('openintro', 'email', 'spam', None, []), 'births14': ('openintro', 'births14', 'lowbirthweight', None, ['weight']),
    'recid': ('wooldridge', 'recid', 'cens', None, ['durat', 'ldurat']), 'icu': ('Stat2Data', 'ICU', 'Survive', None, ['ID']), 'credit_risk': ('Stat2Data', 'CreditRisk', 'Overdrawn', None, []), 'hawks': ('Stat2Data', 'Hawks', 'Species', None, ['BandNumber', 'CaptureTime', 'ReleaseTime']),
    'pines': ('Stat2Data', 'Pines', 'Deer97', None, ['Row', 'Col', 'Hgt97', 'Diam97', 'Needles97']), 'kershaw': ('Stat2Data', 'Kershaw', 'PitchType', None, []), 'indomethacin': ('medicaldata', 'indo_rct', 'outcome', None, ['id', 'bleed']),
    'covid_testing': ('medicaldata', 'covid_testing', 'result', 'positive', ['subject_id', 'fake_first_name', 'fake_last_name', 'ct_result']), 'foodstamp': ('robustbase', 'foodstamp', 'participation', None, []), 'olive': ('dslabs', 'olive', 'region', None, ['area']),
    'nhefs': ('causaldata', 'nhefs_complete', 'death', None, ['seqn', 'yrdth', 'modth', 'dadth', 'wt82', 'wt82_71', 'censored', 'price82', 'tax82', 'price71_82', 'tax71_82', 'sbp', 'dbp']), 'whickham': ('mosaicData', 'Whickham', 'outcome', None, [])}


def frame(name):
    if name in R:
        p, it, t, lab, drop = R[name]
        with contextlib.redirect_stdout(io.StringIO()): d = rdatasets.data(p, it).copy()
        d = d.drop(columns=[c for c in ('rownames',) if c in d]); miss = [c for c in drop if c not in d]
        if miss: print('   not found among the columns of', name, miss)
        y = d[t]; X = d.drop(columns=[t] + [c for c in drop if c in d])
        if lab == 'nonzero': y = (y != 0).map({True: 'yes', False: 'no'}); lab = None
        if lab is not None: y = (y == lab).map({True: 'yes', False: 'no'}); lab = None
        ok = y.notna(); return X[ok].reset_index(drop=True), y[ok].reset_index(drop=True), f'{p}::{it}'
    if name in ('mammography', 'oil_spill'):
        f = {'mammography': 'mammography.csv', 'oil_spill': 'oil-spill.csv'}[name]; d = pd.read_csv(get('https://raw.githubusercontent.com/jbrownlee/Datasets/master/' + f, f), header=None)
        X = d.iloc[:, :-1]; X = X.iloc[:, 1:] if name == 'oil_spill' else X; return X, d.iloc[:, -1].astype(str), 'jbrownlee/Datasets'
    f = get(f'https://media.githubusercontent.com/media/EpistasisLab/pmlb/master/datasets/{urllib.request.quote(name)}/{urllib.request.quote(name)}.tsv.gz', name + '.tsv.gz')
    d = pd.read_csv(f, sep='\t'); return d.drop(columns='target'), d['target'], 'PMLB'


def encode(X):
    out = []
    for c in X.columns:
        v = X[c]
        if str(v.dtype).startswith('datetime') or v.dtype == object and v.map(lambda q: hasattr(q, 'year')).any(): continue
        if v.dtype == bool: out.append(v.astype(float).to_numpy()[:, None]); continue
        if pd.api.types.is_numeric_dtype(v): out.append(pd.to_numeric(v, errors='coerce').astype(float).to_numpy()[:, None]); continue
        v = v.astype(object).where(v.notna(), 'missing').astype(str); u = sorted(v.unique())
        if len(u) > 30 or len(u) < 2: continue
        out.append(np.column_stack([(v == a).to_numpy(float) for a in (u[1:] if len(u) == 2 else u)]))
    A = np.hstack(out); A[~np.isfinite(A)] = np.nan; keep = [j for j in range(A.shape[1]) if len(np.unique(A[~np.isnan(A[:, j]), j])) > 1]; return A[:, keep]


def task(name):
    X, y, src = frame(name); vc = y.value_counts(); ok = [k for k in sorted(vc.index, key=str) if vc[k] >= 20]; note = dict(name=name, source=src, classes=len(vc), N_full=len(y))
    if not ok or (len(vc) == 2 and vc.min() < 20): return {**note, 'why': 'N1 < 20'}, None
    lab = min(ok, key=lambda k: vc[k]); note['minority'] = str(lab); t = (y == lab).to_numpy().astype(int)
    if len(t) - t.sum() < t.sum(): t = 1 - t
    A = encode(X)
    if len(t) > 3000: i = np.sort(train_test_split(np.arange(len(t)), train_size=3000, stratify=t, random_state=0)[0]); A, t = A[i], t[i]; A = A[:, [j for j in range(A.shape[1]) if len(np.unique(A[~np.isnan(A[:, j]), j])) > 1]]
    n, n1 = len(t), int(t.sum()); note.update(N=n, N1=n1, IR=round((n - n1) / max(n1, 1), 2), d=A.shape[1]); why = 'N < 100' if n < 100 else 'N1 < 20' if n1 < 20 else 'IR < 1.5' if (n - n1) / n1 < 1.5 else 'd > 500' if A.shape[1] > 500 else ''
    return {**note, 'why': why}, (A, t) if not why else None


if __name__ == '__main__':
    s = pd.read_csv(get('https://raw.githubusercontent.com/EpistasisLab/pmlb/master/pmlb/all_summary_stats.tsv', 'pmlb_summary_stats.tsv'), sep='\t'); s = s[s.task == 'classification']; rows, keep = [], {}
    for n in list(s.dataset) + ['mammography', 'oil_spill'] + list(R):
        why = 'repeated release' if n.startswith('_deprecated') or n in DUP else 'count table' if n in COUNTS else 'generated' if n.startswith('GAMETES') or n in GEN else 'family used before' if n in USED else ''
        if not why and n in set(s.dataset):
            q = s[s.dataset == n].iloc[0]; why = 'N < 100' if q.n_instances < 100 else 'd > 500' if q.n_features > 500 else ''
        if why: rows.append(dict(name=n, source='PMLB', why=why)); continue
        r, D = task(n); rows.append(r)
        if D is not None: keep[n] = D
    T = pd.DataFrame(rows); T.to_csv(os.path.join(paths.DATA, 'candidates.csv'), index=False); K = T[T.why == '']
    print(T.why.replace('', 'kept').value_counts().to_string()); pd.set_option('display.width', 200); print(K.drop(columns='why').to_string())
    print(T[T.why.isin(['N1 < 20', 'IR < 1.5', 'd > 500', 'N < 100'])][['name', 'N_full', 'N', 'N1', 'IR', 'd', 'why']].to_string())
    np.savez_compressed(os.path.join(paths.DATA, 'new_tasks.npz'), **{f'{n}__X': a.astype(np.float64) for n, (a, t) in keep.items()}, **{f'{n}__y': t.astype(np.int8) for n, (a, t) in keep.items()})
    check('new_tasks.npz')
