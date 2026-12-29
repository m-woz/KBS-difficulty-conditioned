"""Changes during training (protocol label K10): one run of 3000 steps per KEEL dataset, fold, seed (0, 1) and weighting (equal, difficulty, reversed) with ten checkpoints; at each checkpoint the training error and the test recall,
false-positive rate, AUC and AP. Writes results/per_run/keel/trajectory.csv.gz. Usage: python trajectories.py"""
import os, time
import numpy as np, pandas as pd
import paths
import torch, nets as L
from joblib import Parallel, delayed
TMP = paths.parts('trajectories')
STEPS = (10, 20, 50, 100, 200, 300, 600, 1000, 2000, 3000)
CFG = dict(lam_sep=0.0, s_lo=0.005, s_hi=0.03, spread_sign=-1, spread_cap='target', cap_factor=1.5, alloc_round='none', batch_round='stochastic')


def one(ds, fold, seed):
    f = os.path.join(TMP, f'{L.safe_name(ds)}_{fold}_{seed}.pkl')
    if os.path.exists(f): return f
    torch.set_num_threads(1)
    fd = L.load_fold(L.fold_cache_path(paths.STORE, ds, fold, L.DifficultyConfig())); ytr, yte = np.asarray(fd.ytr).astype(int), np.asarray(fd.yte).astype(int); rows = []
    for al in ('uniform', 'delta', 'reverse'):
        def hook(mdl, step):
            p, q = mdl.predict_proba(fd.Xtr), mdl.predict_proba(fd.Xte); m = L.binary_metrics(yte, q)
            rows.append(dict(dataset=ds, fold=fold, seed=seed, alloc=al, step=step, tr_rec=float((p[ytr == 1] >= .5).mean()), tr_fpr=float((p[ytr == 0] >= .5).mean()), tr_auc=float(L.roc_auc_score(ytr, p)),
                             tpr=m['Recall'], fpr=1 - m['Specificity'], prec=m['Precision'], auc=m['AUC'], ap=m['AP'], default_steps=int(np.clip(100 * np.ceil(len(ytr) / 128), 300, 3000))))
        c = L.MVGenClassifier(L.TrainConfig(variant='iwbce', alloc=al, seed=1000 * seed + fold, min_steps=STEPS[-1], max_steps=STEPS[-1], **CFG)); c.hook, c.hook_steps = hook, set(STEPS); c.fit(fd.Xtr, ytr, fd.diff)
    pd.DataFrame(rows).to_pickle(f); return f


if __name__ == '__main__':
    import pipelines as P; data = P.keel(); P.prepare_folds(data); names = sorted(data); t0 = time.time()
    fs = Parallel(n_jobs=paths.JOBS)(delayed(one)(d, k, s) for s in (0, 1) for k in range(10) for d in names)
    D = pd.concat([pd.read_pickle(f) for f in fs]); D.to_csv(os.path.join(paths.out('keel'), 'trajectory.csv.gz'), index=False)
    g = D.groupby(['alloc', 'step', 'dataset'])[['tr_rec', 'tr_fpr', 'tpr', 'fpr', 'auc', 'ap']].mean().groupby(['alloc', 'step']).mean()
    print(g.round(4).to_string()); print(f'done {time.time() - t0:.0f}s')
