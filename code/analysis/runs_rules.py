"""Threshold rules on stored runs, one row per run (main analysis of the article). Usage: python runs_rules.py NAME [NAME ...]; names: see SETS below; any other name is taken as the name of a store of your own (result: per_run/other/NAME.csv.gz).
Rules: A transferred threshold, refitted model; B vote of the inner models, common threshold; C vote, own thresholds; S vote, own thresholds exchanged; M mean of the single inner models at the common threshold (rule I of the article);
R vote of the three refitted seeds, each with its transferred threshold; Aq, Bq, Rq: as A, B, R with the threshold on the cosine scale (logit s - b) / ||a||; E, EB: A, but the vote C or B if the threshold lies outside the score bounds (L, U];
XM, XU: thresholds of one seed on the refitted model of the same seed (3 pairs) and of another seed (6 pairs), mean over the pairs, 'o' = threshold outside the bounds;
SG, SB: threshold as in scikit-learn's TunedThresholdClassifierCV for G-mean and for balanced accuracy, applied to the refitted model.
Suffix @G or @F: threshold chosen for G-mean or for F1 (value = that measure); X1: share of runs with a single predicted class."""
from measures import *
import measures as V, pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score, average_precision_score
from sk_threshold import tuned_threshold
import pipelines as P
FIXED = lambda e, rec: '[fixed' in rec['method']; WITH_RF = lambda e, rec: '[fixed' in rec['method'] or (e in ('kbs', 'kbs_ind') and rec['method'] == 'RF (class weights)')
NOT_CORRECTED = lambda e, rec: '[fixed' in rec['method'] and not (rec['dataset'].startswith('new:') and rec['dataset'][4:] in P.REMOVED + P.CORRECTED)
SETS = {  # name: (stores, condition, folder and file below results/per_run)
    'keel': (['kbs2', 'kbs3', 'kbs'], WITH_RF, 'keel', 'rules'), 'independent': (['kbs2_ind', 'kbs3_ind', 'kbs_ind'], WITH_RF, 'independent', 'rules'),
    'new': (['kbs5_new', 'kbs6_fix'], NOT_CORRECTED, 'new', 'rules'), 'new_first87': (['kbs5_new'], FIXED, 'new', 'rules_first87'),
    'keel_scale': (['kbs5'], FIXED, 'keel', 'rules_scale'), 'independent_scale': (['kbs5_ind'], FIXED, 'independent', 'rules_scale'), 'new_scale': (['kbs6_scale'], FIXED, 'new', 'rules_scale'),
    'embeddings': (['kbs5_emb'], FIXED, 'embeddings', 'rules'), 'leaves': (['kbs6_leaf'], FIXED, 'embeddings', 'rules_leaves')}


def cell(files):
    D = []
    for path in files:
        rec = json.load(open(path)); assert rec.get('status') == 'ok', path
        z = npz(path); D.append((rec, {k: z[k] for k in z.files}))
    D.sort(key=lambda q: q[0]['seed']); R, T0, Tq, S0, Q0, B0 = [], {'G': [], 'F': []}, {'G': [], 'F': []}, [], [], []
    for rec, z in D:
        y, ytr = z['y'].astype(int), z['x_ytr'].astype(int); s, oof, inn = z['p0'].astype(float), z['x_oof'].astype(float), z['x_inner_te'].astype(float); K, i = len(inn), rec['info']; net = '[fixed' in rec['method']; norm = net and 'no norm' not in rec['method']
        fid = inner_folds(rec, z, ytr, K)
        r = dict(dataset=rec['dataset'], fold=rec['fold'], seed=rec['seed'], method=rec['method'], K=K, n1tr=int(ytr.sum()), ntr=len(ytr), AUC=roc_auc_score(y, s), AP=average_precision_score(y, s), TPR=float((s[y == 1] >= .5).mean()), FPR=float((s[y == 0] >= .5).mean())); S0.append(s)
        if norm:
            H = z['x_heads']; b0, w0 = i['head_b'], i['head_w']; q, qo, qi = (lg(s) - b0) / w0, (lg(oof) - H[fid, 0]) / H[fid, 1], (lg(inn) - H[:, :1]) / H[:, 1:]; L, U = 1 / (1 + math.exp(w0 - b0)), 1 / (1 + math.exp(-w0 - b0)); Q0.append(q); B0.append((L, U)); r.update(b=b0, w=w0, L=L, U=U, near3=float((q[y == 0] + 1 < 1e-3).mean()))
        for c, crit, m in (('G', 'G', 'G'), ('F', 'F1', 'F1')):
            put = lambda tag, a: r.update({f'{tag}@{c}': a[m], f'{tag}1@{c}': a['allpos'] + a['allneg']}); avg = lambda L_: {k: float(np.mean([a[k] for a in L_])) for k in (m, 'allpos', 'allneg')}
            t = V.thr(ytr, oof, crit); T0[c].append(t); tk = [V.thr(ytr[fid == k], oof[fid == k], crit) for k in range(K)]; A, B, C = V.at(y, s, t), V.at(y, vote(inn, [t] * K), .5), V.at(y, vote(inn, tk), .5)
            put('A', A); r[f't@{c}'], r[f'allposA@{c}'], r[f'allnegA@{c}'] = t, A['allpos'], A['allneg']; put('B', B); put('C', C); put('S', avg([V.at(y, vote(inn, [tk[(k + j) % K] for k in range(K)]), .5) for j in range(1, K)])); put('M', avg([V.at(y, inn[k], t) for k in range(K)]))
            if norm: tq = V.thr(ytr, qo, crit); Tq[c].append(tq); put('Aq', V.at(y, q, tq)); put('Bq', V.at(y, vote(qi, [tq] * K, same), .5)); out = t <= L or t > U; r[f'flag@{c}'] = float(out); put('E', C if out else A); put('EB', B if out else A)
        for tag, crit in (('SG', 'G'), ('SB', 'BA')):
            t = tuned_threshold(ytr, oof, fid, crit); r[f'{tag}err'] = float(t is None)
            if t is not None: a = V.at(y, s, t); r[f'{tag}@G'], r[f'{tag}1@G'], r[f'{tag}t'] = a['G'], a['allpos'] + a['allneg'], t
        R.append(r)
    if len(D) == 3:
        y = D[0][1]['y'].astype(int)
        for c, m in (('G', 'G'), ('F', 'F1')):
            for tag, S, T, f in (('R', S0, T0, lg), ('Rq', Q0, Tq, same)):
                if len(S) == 3:
                    a = V.at(y, vote(np.array(S), T[c], f), .5)
                    for r in R: r[f'{tag}@{c}'] = a[m]; r[f'{tag}1@{c}'] = a['allpos'] + a['allneg']
            P = {(i, j): V.at(y, S0[j], T0[c][i]) for i in range(3) for j in range(3)}
            for tag, sel in (('XM', [(i, i) for i in range(3)]), ('XU', [(i, j) for i in range(3) for j in range(3) if i != j])):
                v = {f'{tag}@{c}': np.mean([P[p][m] for p in sel]), f'{tag}1@{c}': np.mean([P[p]['allpos'] + P[p]['allneg'] for p in sel])}
                if B0: v[f'{tag}o@{c}'] = np.mean([T0[c][i] <= B0[j][0] or T0[c][i] > B0[j][1] for i, j in sel])
                for r in R: r.update({k: float(x) for k, x in v.items()})
    return R


if __name__ == '__main__':
    for name in sys.argv[1:]:
        stores, take, folder, file = SETS.get(name, ([name], lambda e, rec: True, 'other', name)); G = cells(stores, take); D = pd.DataFrame([r for q in Parallel(n_jobs=paths.JOBS, batch_size=8)(delayed(cell)(v) for v in G.values()) for r in q])
        assert not D.duplicated(['dataset', 'fold', 'seed', 'method']).any(); paths.save(D, folder, file)
