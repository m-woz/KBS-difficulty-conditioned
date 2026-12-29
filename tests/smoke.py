"""The chain training -> tables with one row per run -> verification on one small synthetic dataset, one fold, three seeds, 60 training steps, in a temporary folder; no data needed. The numbers have no meaning. Usage: python tests/smoke.py"""
import os, sys, tempfile, subprocess, time, shutil
HERE = os.path.dirname(os.path.abspath(__file__)); CODE = os.path.join(HERE, '..', 'code')
if len(sys.argv) > 1:                                         # called below with the environment of the temporary folder
    sys.path.insert(0, CODE); import numpy as np, pipelines as P, size_experiments as Z
    from sklearn.datasets import make_classification
    X, y = make_classification(n_samples=300, n_features=6, n_informative=4, n_redundant=1, weights=[.9], class_sep=.8, random_state=0); D = {'ecoli3': (X, y)}; P.keel = lambda: D; nf = 1; P.BASE_CFG = P.L.replace(P.BASE_CFG, min_steps=60, max_steps=60)
    if sys.argv[1] == '0': P.run('kbs', D, [m for m in P.ALL26 if m.resampler != 'rbccr'], nf=nf); P.CTX['pred_dtype'] = np.float64; P.run('kbs2', D, P.CONTROLS, nf=nf)
    else:
        P.run('kbs3', D, P.NONORM + P.ORDERED + P.COPIES + [P.LA_HEADS, P.FOCAL_HEADS], nf=nf); P.run('kbs5', D, P.SCALE, nf=nf); g = np.repeat(np.arange(100), 3); P.run('kbs6_fix', {'fix:units': (X, y)}, P.NORM[:1] + P.NONORM[:1], {'fix:units': g}, nf=nf)
        Z.first(D, folds=range(nf)); Z.factorial(D, folds=range(nf)); import mixtures_logits as Q; [Q.one((2, 5, 1.5), 500, r) for r in range(2)]; import gradient_variance as V; P.prepare_folds(D, range(nf)); print('variance:', len(V.bench('ecoli3', 0)), 'rows')
    sys.exit()
tmp = tempfile.mkdtemp(prefix='tt_smoke_'); t0 = time.time(); env = {**os.environ, 'TT_WORK': os.path.join(tmp, 'work'), 'TT_RUNS': os.path.join(tmp, 'per_run'), 'TT_OUT': tmp, 'TT_DATA': tmp}; env.pop('SCORES_DOUBLE', None); A = os.path.join(CODE, 'analysis')


def go(cmd, cwd=HERE, **e):
    print('>>> ' + ' '.join(os.path.basename(c) for c in cmd), flush=True); r = subprocess.run([sys.executable, *cmd], cwd=cwd, env={**env, **e}, capture_output=True, text=True)
    if r.returncode: print(r.stdout[-1500:], r.stderr[-3000:]); raise SystemExit('smoke test failed')
    print('    ' + r.stdout.strip().split('\n')[-1])


for d in '01': go([os.path.abspath(__file__), d], SCORES_DOUBLE=d)
for c in ('runs_metrics.py keel', 'runs_metrics.py keel third', 'runs_ranking.py keel', 'runs_thresholds.py keel', 'runs_votes.py keel', 'runs_rules.py keel keel_scale', 'runs_size.py', 'runs_factorial.py', 'runs_mixtures.py', 'verify.py 1'): go(c.split(), A)
print(f'smoke test passed in {time.time() - t0:.0f} s'); shutil.rmtree(tmp)
