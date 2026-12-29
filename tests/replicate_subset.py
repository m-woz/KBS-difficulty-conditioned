"""Small replication for any computer: 600 runs of the article (10 KEEL datasets with fewer than 600 objects, 2 networks, 10 folds, 3 seeds) are trained again and the means are compared with the published ones. About 10 minutes on 4 fast cores, 30 minutes on 2.
Own store (work/replication), so the other experiments are not touched. Usage: python tests/replicate_subset.py"""
import os, sys, subprocess
HERE = os.path.dirname(os.path.abspath(__file__)); CODE = os.path.join(HERE, '..', 'code')
if 'TT_REPLICATION' not in os.environ:                        # start again with the folders of the replication
    sys.path.insert(0, CODE); import paths
    W = os.path.join(paths.WORK, 'replication'); env = {**os.environ, 'TT_REPLICATION': '1', 'TT_WORK': W, 'TT_RUNS': os.path.join(W, 'per_run'), 'TT_OUT': W, 'SCORES_DOUBLE': '0'}
    sys.exit(subprocess.run([sys.executable, os.path.abspath(__file__)], env=env).returncode)
sys.path[:0] = [CODE, os.path.join(CODE, 'analysis')]
import numpy as np, pandas as pd, paths, pipelines as P
if __name__ == '__main__':
    P.CTX['pred_dtype'] = np.float64; K = P.keel(); n = sorted([k for k in K if len(K[k][1]) < 600], key=lambda k: (1 - K[k][1].mean()) / K[k][1].mean()); pick = n[::max(1, len(n) // 10)][:10]
    P.run('kbs2', {k: K[k] for k in pick}, [P.NORM[0], P.NORM[3]]); subprocess.run([sys.executable, os.path.join(CODE, 'analysis', 'runs_rules.py'), 'kbs2'], check=True)
    N, O = pd.read_csv(paths.table('other', 'kbs2')), pd.read_csv(os.path.join(paths.PUBLISHED, 'per_run', 'keel', 'rules.csv.gz')); O = O[O.dataset.isin(pick) & O.method.isin(N.method.unique())]
    print(f"\n{'network':24s}{'measure':34s}{'article':>9s}{'new':>9s}{'difference':>12s}{'its SE':>9s}")
    for m in N.method.unique():
        for c, t in (('AUC', 'AUC'), ('AP', 'AP'), ('A@G', 'rule A, G-mean'), ('B@G', 'rule B, G-mean'), ('A1@G', 'rule A, runs with a single class'), ('B1@G', 'rule B, runs with a single class')):
            a, b = [q[q.method == m].groupby('dataset')[c].mean() for q in (O, N)]; d = b - a; print(f'{m:24s}{t:34s}{a.mean():9.3f}{b.mean():9.3f}{d.mean():+12.4f}{d.std(ddof=1) / len(d) ** .5:9.4f}')
    print('\nMeans over the 10 datasets. On the processor type of the original runs all differences are 0.')
