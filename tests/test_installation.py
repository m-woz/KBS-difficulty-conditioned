"""Checks of an installation. Usage: python tests/test_installation.py [quick]
1. exact signed-rank test against complete enumeration; 2. threshold as in scikit-learn against TunedThresholdClassifierCV; 3. the two implementations of the G-mean threshold; 4. score bounds of Proposition 3 on trained networks;
5. (needs data/keel, not with 'quick') runs of the article are trained again and compared with the stored scores: dataset ecoli3, first fold, one seed, every pipeline and every training block. The scores of the article were computed on an ARM processor (Apple M
series, Linux, Python 3.10). On the same type of processor they are reproduced bit by bit. On x86 processors PyTorch draws other dropout masks from the same seed, so single runs differ as with another seed."""
import os, sys, glob, math, time, subprocess
HERE = os.path.dirname(os.path.abspath(__file__)); CODE = os.path.join(HERE, '..', 'code')
if len(sys.argv) > 1 and sys.argv[1] == 'block':              # one process per precision of the scores, called by reference() below
    os.environ['SCORES_DOUBLE'] = sys.argv[2]
sys.path.insert(0, CODE); import paths; import numpy as np
REF = os.path.join(HERE, 'reference_runs.npz')


def block(double, out):
    """Trains the jobs of the reference file that belong to this precision and stores them in the format of the reference file."""
    import nets as L, pipelines as P, size_experiments as Z
    D = {'ecoli3': P.keel()['ecoli3']}; R = {}; skip = [] if os.path.exists(os.path.join(paths.RBCCR, 'algorithm.py')) else ['rbccr']
    SETS = {'0': [('kbs', [m for m in P.ALL26 if m.name != 'LDAM-DRW']), ('kbs2', P.CONTROLS)], '1': [('kbs3', P.NONORM + P.ORDERED + P.COPIES + [P.LA_HEADS, P.FOCAL_HEADS]), ('kbs5', P.SCALE)]}[double]
    folds = {k: P.folds_of(y)[:1] for k, (X, y) in D.items()}
    for store, ms in SETS:
        P.CTX['pred_dtype'] = np.float32 if store == 'kbs' else np.float64            # as in the article: the first two blocks stored single precision
        ms = [m for m in ms if m.resampler not in skip]; df = L.run_experiment(store, D, ms, paths.STORE, P.BASE_CFG, P.BASE_DIFF, {**P.CTX, 'groups': {}}, folds=folds, seeds=(0,), n_jobs=paths.JOBS, verbose=0); assert not df.attrs.get('errors'), df.attrs['errors'][0]['error'][-600:]
        for m in ms: f, = glob.glob(glob.escape(os.path.join(paths.STORE, 'preds', store, 'ecoli3', 'fold00', L.safe_name(m.name) + '__s0__')) + '*.npz'); z = np.load(f); R[f'{store}|{m.name}|p'], R[f'{store}|{m.name}|oof'] = z['p0'], z['x_oof']
    if double == '1':
        Z.first(D, folds=[0]); Z.factorial(D, folds=[0], specs=(P.NORM[0], P.NORM[3]))
        for store, keys in (('kbs5_f2', ('oof3', 'oof5', 'oof10', 'p_a', 'p_b', 'p_c', 'p_d', 'p_e')), ('kbs6_w', None)):
            for m in (P.NORM[0], P.NORM[3]): z = np.load(os.path.join(paths.STORE, 'preds', store, 'ecoli3', f'fold00__{L.safe_name(m.name)}.npz')); R.update({f'{store}|{m.name}|{k}': z[k] for k in (keys or [k for k in z.files if k.startswith('p_')])})
    np.savez_compressed(out, **R)


def compare(R, N):
    """Largest difference of the scores and of the measures at the transferred threshold."""
    import measures as V, pipelines as P
    y = P.keel()['ecoli3'][1]; tr, te = P.folds_of(y)[0]; rows = []
    for k in N.files:
        a, b = R[k].astype(float), N[k].astype(float); rows.append((k.split('|')[0], abs(a - b).max(), k))
    for store in sorted({r[0] for r in rows}): q = [r for r in rows if r[0] == store]; m = max(q, key=lambda r: r[1]); print(f'   {store:8s} {len(q):3d} score vectors, {sum(r[1] == 0 for r in q)} identical, largest difference {m[1]:.2g}' + (f' ({m[2]})' if m[1] else ''))
    dg = []
    for k in N.files:
        if k.endswith('|p'): g = [V.at(y[te], Q[k].astype(float), V.thr(y[tr], Q[k[:-1] + 'oof'].astype(float), 'G'))['G'] for Q in (R, N)]; dg.append(abs(g[0] - g[1]))
    d = max(r[1] for r in rows); print(f'   G-mean at the transferred threshold: {sum(q == 0 for q in dg)} of {len(dg)} pipelines identical, largest difference {max(dg):.3f}')
    print('   -> ' + ('bit-identical to the article' if d == 0 else 'equal up to rounding (single precision)' if d < 1e-5 else 'the dropout masks or the versions differ from the original runs, so every run is a repetition with other random numbers. This is normal on x86 processors (README, Section 8); compare means over datasets instead')); return d


def reference():
    if not os.path.exists(os.path.join(paths.KEEL, 'ecoli3.dat')): print('5. skipped: no KEEL data (python reproduce.py data keel)'); return
    import tempfile
    tmp = tempfile.mkdtemp(prefix='tt_test_'); t0 = time.time(); N = {}
    for d in ('0', '1'):
        f = os.path.join(tmp, f'new{d}.npz'); subprocess.run([sys.executable, os.path.abspath(__file__), 'block', d, f], check=True, env={**os.environ, 'TT_WORK': os.path.join(tmp, 'work'), 'TT_DATA': paths.DATA}, stdout=subprocess.DEVNULL); N.update(np.load(f))
    np.savez(os.path.join(tmp, 'new.npz'), **N); print(f'5. {len(N)} score vectors of ecoli3, fold 0, seed 0 trained again in {time.time() - t0:.0f} s'); compare(np.load(REF), np.load(os.path.join(tmp, 'new.npz'))); import shutil; shutil.rmtree(tmp)


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'block': block(sys.argv[2], sys.argv[3]); sys.exit()
    A = os.path.join(CODE, 'analysis'); r = lambda f: subprocess.run([sys.executable, f], cwd=A, capture_output=True, text=True, check=True).stdout.strip().replace('\n', '\n   ')
    print('1.', r('exact.py')); print('2.', r('sk_threshold.py')); import measures as V, nets as L
    rng = np.random.default_rng(0); d = 0.
    for _ in range(300): n = int(rng.integers(20, 200)); y = (rng.random(n) < .2).astype(int); y[:3] = 1, 1, 0; s = np.round(rng.random(n) * .5 + .3 * y, int(rng.integers(1, 5))); d = max(d, abs(V.thr(y, s, 'G') - L.gmean_threshold(y, s)))
    print('3. largest difference between the two implementations of the threshold', d); assert d < 1e-12
    X = rng.normal(size=(300, 4)); y = (X[:, 0] + .5 * rng.normal(size=300) > 1.2).astype(int); sg = lambda v: 1 / (1 + math.exp(-v))
    for tag, c in (('learned head', {}), ('fixed scale 2', dict(head_scale=2.0))): m = L.MVGenClassifier(L.TrainConfig(variant='wbce', loss_norm='fixed', min_steps=300, max_steps=300, **c)).fit(X, y); p = m.predict_proba(np.vstack([X, 50 * X])); lo, hi = sg(m.head[0] - m.head[1]), sg(m.head[0] + m.head[1]); print(f'4. {tag}: scores in [{p.min():.4f}, {p.max():.4f}], bounds ({lo:.4f}, {hi:.4f})'); assert p.min() >= lo - 1e-6 and p.max() <= hi + 1e-6
    if 'quick' not in sys.argv: reference()
