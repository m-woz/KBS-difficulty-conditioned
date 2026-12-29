"""The 26 pipelines and their variants, the datasets, and the function that runs one block of jobs.

Names of the networks: wBCE (class weights in the loss), iw-loss(delta) (object weights 1 + k_i in the loss), iw-BCE(uniform | delta | shuffled delta | reversed delta) (multiplicities k_i as copies
in the mini-batch). Variants are given in square brackets:
  [fixed]            the summed loss is divided by a constant (Proposition 1), learned head, unit-length embedding
  [no norm]          the classifier acts on the embedding without normalisation;  [fixed, no norm] both
  [fixed, scale 2]   head 2 cos(a, z) without a bias
  [fixed, m=1|8]     one or eight copies per drawn object instead of four
Without brackets: usual reduction of the loss. [heads]: a repeated run in which the parameters of the heads were stored."""
import os, glob, time, threading
import paths
import numpy as np
import nets as L

SEEDS = (0, 1, 2)
BASE_CFG, BASE_DIFF = L.TrainConfig(min_steps=300, max_steps=3000), L.DifficultyConfig()
CTX = dict(threads=1, save_preds=True, pred_dtype=np.float64 if L.DOUBLE_SCORES else np.float32,
           rbccr=dict(repo=paths.RBCCR, cache_dir=os.path.join(paths.STORE, 'cache', 'rbccr'), energies=[0.5, 1.0, 2.5, 5.0, 10.0, 25.0, 50.0, 100.0], gammas=[0.5, 1.0, 2.5, 5.0, 10.0], regions=['E'], proxy='svm', seed=42))
M = L.MethodSpec
GEN = dict(lam_sep=0.0, s_lo=0.005, s_hi=0.03, spread_sign=-1, spread_cap='target', cap_factor=1.5)
NEW = dict(alloc_round='none', batch_round='stochastic')       # allocation without rounding, batch balanced in expectation
THR = dict(inner=3, metric='gmean', keep_raw=True, split='fold')


def G(name, variant, **cfg):
    return M(name, variant=variant, cfg={**GEN, **NEW, **cfg}, threshold=THR)


NETS = [M('plain', variant='plain', threshold=THR), M('wBCE', variant='wbce', threshold=THR),
        G('iw-BCE(uniform)', 'iwbce', alloc='uniform'), G('iw-BCE(delta)', 'iwbce'), G('iw-BCE(shuffled delta)', 'iwbce', alloc='shuffled'), G('iw-BCE(reversed delta)', 'iwbce', alloc='reverse'),
        G('iw-loss(delta)', 'iwloss'), G('iw-BCE(kNN)', 'iwbce', difficulty_source='knn'), G('Gauss(delta)', 'gauss'), G('MVGen-adv', 'mvgen', gen_mode='adv'),
        M('SMOTE->net', variant='plain', resampler='smote', threshold=THR), M('RB-CCR->net', variant='plain', resampler='rbccr', threshold=THR),
        M('Focal', variant='focal', threshold=THR), M('LA', variant='la', threshold=THR), M('LDAM-DRW', variant='ldam', threshold=THR),
        M('CB', variant='cb', tune={'cb_beta': [0.9, 0.99, 0.999, 0.9999]}, tune_metric='bac', threshold=THR)]
CLASSICAL = [M('RF', kind='sk', sk_model='rf', threshold=THR), M('RF (class weights)', kind='sk', sk_model='rf', variant='wbce', threshold=THR), M('iw-RF(delta)', kind='sk', sk_model='rf', variant='iwbce', cfg=NEW, threshold=THR),
             M('SMOTE->RF', kind='sk', sk_model='rf', resampler='smote', threshold=THR), M('RB-CCR->RF', kind='sk', sk_model='rf', resampler='rbccr', threshold=THR),
             M('SVM', kind='sk', sk_model='svm', threshold=THR), M('SMOTE->SVM', kind='sk', sk_model='svm', resampler='smote', threshold=THR), M('RB-CCR->SVM', kind='sk', sk_model='svm', resampler='rbccr', threshold=THR),
             M('LightGBM', kind='sk', sk_model='lgbm', threshold=THR), M('LightGBM (class weights)', kind='sk', sk_model='lgbm', variant='wbce', threshold=THR)]
ALL26 = NETS + CLASSICAL
ALL14 = [m for m in ALL26 if m.name in ('plain', 'wBCE', 'iw-BCE(uniform)', 'iw-BCE(delta)', 'iw-BCE(shuffled delta)', 'iw-BCE(reversed delta)', 'iw-loss(delta)', 'iw-BCE(kNN)', 'SMOTE->net', 'LA', 'LDAM-DRW',
                                        'RF (class weights)', 'SMOTE->RF', 'LightGBM (class weights)')]


def four(tag, c):
    """The four networks of the design."""
    return [M(f'wBCE [{tag}]', variant='wbce', cfg=c, threshold=THR), G(f'iw-loss(delta) [{tag}]', 'iwloss', **c), G(f'iw-BCE(uniform) [{tag}]', 'iwbce', alloc='uniform', **c), G(f'iw-BCE(delta) [{tag}]', 'iwbce', **c)]


FX, NN = dict(loss_norm='fixed'), dict(embed_norm=False)
NORM, NONORM, SCALE = four('fixed', FX), four('fixed, no norm', {**FX, **NN}), four('fixed, scale 2', dict(**FX, head_scale=2.0)); EIGHT = NORM + NONORM
CONTROLS = NORM + four('no norm', NN) + [G('iw-BCE(reversed delta) [no norm]', 'iwbce', alloc='reverse', **NN), M('LDAM-DRW', variant='ldam', threshold=THR)]
ORDERED = [G('iw-BCE(shuffled delta) [fixed]', 'iwbce', alloc='shuffled', **FX), G('iw-BCE(reversed delta) [fixed]', 'iwbce', alloc='reverse', **FX), G('iw-BCE(reversed delta, gate) [fixed]', 'iwbce', alloc='reverse_gate', **FX)]
COPIES = [G(f'iw-BCE({n}) [fixed, m={m}]', 'iwbce', alloc=a, m_per_draw=m, **FX) for m in (1, 8) for n, a in (('uniform', 'uniform'), ('delta', 'delta'))]
LA_HEADS, FOCAL_HEADS = M('LA [heads]', variant='la', threshold=THR), M('Focal [heads]', variant='focal', threshold=THR)

INDEPENDENT = ['ada', 'car_good', 'car_vgood', 'cm1', 'kc1', 'pc1', 'dermatology_6', 'german', 'hepatitis', 'hypothyroid', 'new_thyroid1', 'kddcup_rootkit_imap_vs_back', 'kddcup_guess_passwd_vs_satan', 'led7digit_0_2_4_5_6_7_8_9_vs_1',
               'segment0', 'shuttle_c0_vs_c4', 'spectf', 'sylva', 'vowel0', 'wisconsin', 'hiva', 'cleveland_0_vs_4', 'satimage']
REMOVED = ['attrition', 'churn', 'analcatdata_creditscore', 'schizo']
CORRECTED = ['clean2', 'collins', 'biomed', 'backache', 'bacteria', 'covid_testing', 'resume_names', 'nass_cds']


# ------------------------------------------------------------------ data: name -> (X, y), y = 1 is the minority class
def keel():
    data = L.load_keel_folder(paths.KEEL, names=paths.keel_names())
    if len(data) != 56: raise SystemExit(f'{len(data)} of the 56 KEEL datasets found in {paths.KEEL}; run: python reproduce.py data keel')
    return data


def independent():
    import imbalanced_databases as imbd
    from imbalanced_databases import _imbalanced_databases as IM
    from sklearn.preprocessing import OneHotEncoder as _OHE
    IM.OneHotEncoder = lambda sparse=False, **kw: _OHE(sparse_output=sparse, **kw)    # the package was written for an older scikit-learn
    out = {}
    for n in INDEPENDENT: d = getattr(imbd, 'load_' + n)(); out['ind:' + n] = (np.asarray(d['data'], dtype=float), (np.asarray(d['target']) == 1).astype(int))
    return out


def load(file, prefix, strip=''):
    """Tasks of an npz file with <name>__X, <name>__y and, if units are kept together, <name>__g."""
    path = os.path.join(paths.DATA, file)
    if not os.path.exists(path): raise SystemExit(f'{path} is missing; run: python reproduce.py data')
    z = np.load(path); D, U = {}, {}
    for n in [f[:-3] for f in z.files if f.endswith('__y')]:
        k = prefix + n.replace(strip, ''); D[k] = (np.asarray(z[n + '__X'], float), np.asarray(z[n + '__y']).astype(int)); g = z[n + '__g'] if n + '__g' in z.files else None; U[k] = None if g is None or (g < 0).all() else np.asarray(g)
    return D, U


def new83():
    D, _ = load('new_tasks.npz', 'new:'); D = {k: v for k, v in D.items() if k[4:] not in REMOVED + CORRECTED}; F, U = load('corrected_tasks.npz', 'fix:'); assert len(D) == 75 and len(F) == 8
    return {**D, **F}, {**{k: None for k in D}, **U}


# ------------------------------------------------------------------ one block of jobs
def folds_of(y, units=None):
    """5 x 2 folds; with units (molecules, persons, leaves, ...) none of them occurs on both sides."""
    from sklearn.model_selection import StratifiedGroupKFold
    return L.make_folds(y, n_repeats=5) if units is None else [(a, b) for i in range(5) for a, b in StratifiedGroupKFold(2, shuffle=True, random_state=42 + i).split(y, y, units)]


def log(msg):
    os.makedirs(paths.WORK, exist_ok=True)
    with open(os.path.join(paths.WORK, 'progress.log'), 'a') as f: f.write(time.strftime('%Y-%m-%d %H:%M') + ' | ' + msg + '\n')
    print(msg, flush=True)


def n_done(exp, datasets, methods):
    pre = tuple(L.safe_name(m.name) + '__' for m in methods)
    return sum(os.path.basename(f).startswith(pre) for d in datasets for f in glob.glob(os.path.join(paths.STORE, 'results', L.safe_name(exp), L.safe_name(d), '*', '*.json')))


def progress(name, count, total):
    """Writes the number of finished jobs to work/progress.log every ten minutes; returns the event that stops it."""
    stop, n0, t0 = threading.Event(), count(), time.time()

    def loop():
        while not stop.wait(600): n = count(); log(f'[{name}] {n}/{total} jobs ({100 * n / total:.0f}%), rough ETA ~{(total - n) / max((n - n0) / (time.time() - t0), 1e-9) / 60:.0f} min')
    threading.Thread(target=loop, daemon=True).start(); log(f'[{name}] start: {total} jobs, {n0} done'); return stop


def run(exp, D, methods, units=None, seeds=SEEDS, nf=10):
    """All methods x folds x seeds on the datasets D. Finished jobs are skipped, so an interrupted run is continued by the same command."""
    units = units or {}; folds = {k: folds_of(y, units.get(k))[:nf] for k, (X, y) in D.items()}; ctx = {**CTX, 'groups': {k: [units[k][tr] for tr, te in folds[k]] for k in D if units.get(k) is not None}}
    for k in ctx['groups']:
        for tr, te in folds[k]: assert not set(units[k][tr]) & set(units[k][te])
    stop = progress(exp, lambda: n_done(exp, D, methods), len(D) * nf * len(seeds) * len(methods))
    df = L.run_experiment(exp, D, methods, paths.STORE, BASE_CFG, BASE_DIFF, ctx, folds=folds, seeds=seeds, n_jobs=paths.JOBS, verbose=0); stop.set(); bad = len(df.attrs.get('errors', []))
    log(f'[{exp}] finished: {len(df)} result rows, failed jobs {bad}')
    if bad: raise SystemExit(f'{bad} jobs of {exp} failed; the error messages are in the JSON files below {paths.STORE}/results/{exp}')
    return df


def prepare_folds(D, folds=range(10)):
    """Standardised folds with their difficulty scores (work/store/cache), for scripts that do not use run()."""
    from joblib import Parallel, delayed
    J = [(paths.STORE, d, f, X, y, tr, te, BASE_DIFF) for d, (X, y) in D.items() for f, (tr, te) in enumerate(L.make_folds(y, n_repeats=5)) if f in folds and not os.path.exists(L.fold_cache_path(paths.STORE, d, f, BASE_DIFF))]
    if J: Parallel(n_jobs=paths.JOBS)(delayed(L._prep_fold_job)(*j) for j in J)
