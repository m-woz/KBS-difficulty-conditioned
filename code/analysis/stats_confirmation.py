"""Confirmation on the new tasks (protocol K13), the same analyses on the benchmarks and the embeddings, fixed scale, first experiment on objects, steps and seed.
Usage: python stats_confirmation.py          83 corrected new tasks, leaves kept together   -> results/numbers/confirmation.json
       python stats_confirmation.py first    87 tasks as first selected                     -> results/numbers/confirmation_first87.json"""
from stats_common import *
FIRST = 'first' in sys.argv[1:]; NUM = {}
FILES = {'kbs': ('keel', 'rules'), 'kbs_ind': ('independent', 'rules'), 'new': ('new', 'rules_first87' if FIRST else 'rules'), 'scale_kbs': ('keel', 'rules_scale'), 'scale_ind': ('independent', 'rules_scale')}


def load(name):
    if name.startswith('emb'):
        J = pd.read_csv(paths.table('embeddings', 'rules'))
        if not FIRST: L = pd.read_csv(paths.table('embeddings', 'rules_leaves')); L['dataset'] = L.dataset.str.replace('leaf:', 'emb:img_'); J = pd.concat([J[J.dataset.str.contains('txt_')], L])
        if name != 'emb': J = J[J.dataset.str.contains(name[4:] + '_')]
    else:
        f = paths.table(*FILES[name])
        if not os.path.exists(f): return None, None
        J = pd.read_csv(f); J['dataset'] = J.dataset.str.replace('fix:', 'new:'); J = J[J.method.str.contains('[fixed', regex=False)]
    return unstacked(J.copy())


# ---------------------------------------------------------------- F4 (stored runs), F1 (new tasks), F5 (embeddings): the same analyses
for name in ('kbs', 'kbs_ind', 'new', 'emb', 'emb_img', 'emb_txt'):
    J, X = load(name)
    if J is None: continue
    N = NUM[name] = dict(means=means(X), runs=len(J), datasets=int(J.dataset.nunique()))
    N['F4'] = {**contrasts(X, fx, 'G', (('Rq', 'R'), ('Rq', 'A'), ('Aq', 'A'), ('B', 'Rq'), ('C', 'Rq'), ('Bq', 'B'), ('R', 'A')), 'G@tG'), **contrasts(X, fx, 'F', (('Rq', 'R'), ('Rq', 'A'), ('Aq', 'A'), ('B', 'Rq'), ('C', 'Rq'), ('B', 'A')), 'F1@tF1')}
    N['F4share'] = {m: {c: float((X[f'Rq@{c}'][fx(m)] - X[f'A@{c}'][fx(m)]).mean() / (X[f'B@{c}'][fx(m)] - X[f'A@{c}'][fx(m)]).mean()) for c in 'GF'} for m in FOUR}
    N['C1'] = contrasts(X, fx, 'G', (('B', 'A'), ('C', 'A'), ('C', 'B'), ('C', 'S')), 'G@tG'); N['C1n'] = contrasts(X, fn, 'G', (('B', 'A'), ('C', 'B')), 'G@tG'); N['RQ3'] = rq3(X)
    N['C4'] = group([dict(a=m, norm=float(X['A1@G'][fx(m)].mean()), none=float(X['A1@G'][fn(m)].mean()), **summ(X['A1@G'][fx(m)] - X['A1@G'][fn(m)])) for m in FOUR]); N['C4G'] = group([dict(a=m, **summ(X['A@G'][fn(m)] - X['A@G'][fx(m)], 'G@tG')) for m in FOUR])
    H = J[J.method.isin([fx(m) for m in FOUR])]; ap, s1, fl = H['allposA@G'] > 0, H['A1@G'] > 0, H['flag@G'] > 0
    N['S1'] = dict(runs=len(H), single=int(s1.sum()), allpos=int(ap.sum()), allpos_le=int((ap & (H['t@G'] <= H.L)).sum()), flagged=int(fl.sum()), flagged_single=int((fl & s1).sum()), datasets=int(H[s1].dataset.nunique()), q_single=int((H['Aq1@G'] > 0).sum()), near3=float(H.near3.mean()), near3_q=[float(v) for v in H.near3.quantile([.25, .5, .75])])
    N['S4'] = {t: {c: {k: summ(X[c][tg(a)] - X[c][tg(b)], {'AP': 'AP', 'AUC': 'AUC'}.get(c)) for k, (a, b) in dict(copies=(D, U), loss=(IL, WB)).items()} for c in ('AP', 'AUC', 'TPR', 'FPR')} for t, tg in (('norm', fx), ('none', fn))}
    N['norm_effect'] = {c: group([dict(a=m, **summ(X[c][fx(m)] - X[c][fn(m)], c)) for m in FOUR]) for c in ('AP', 'AUC')}; f = H.assign(s=s1).groupby('dataset').s.mean(); N['by_dataset'] = {k: float(v) for k, v in f.items()}; N['per_task'] = {c: {m: {k: float(v) for k, v in X[c][m].items()} for m in X[c].columns} for c in ('AUC', 'AP', 'A@G', 'B@G', 'A1@G', 'near3')} if name.startswith('emb') else {}
# ---------------------------------------------------------------- not in the protocol, added after C2 had failed: results by the number of minority objects in the training part
for name in ('kbs', 'kbs_ind', 'new'):
    J, X = load(name)
    if J is None: continue
    n1 = J.groupby('dataset').n1tr.mean(); mech = sum(X['A@F'][fx(a)] - X['A@F'][fx(b)] for a, b in PAIRS.values()) / 2; inter = mech - sum(X['A@F'][fn(a)] - X['A@F'][fn(b)] for a, b in PAIRS.values()) / 2; gain = sum(X['B@G'][fx(m)] - X['A@G'][fx(m)] for m in FOUR) / 4; one = sum(X['A1@G'][fx(m)] for m in FOUR) / 4
    B = {'<20': n1 < 20, '20-50': (n1 >= 20) & (n1 < 50), '>=50': n1 >= 50}; NUM[name]['by_size'] = dict(median=float(n1.median()), rho={k: [float(q) for q in stats.spearmanr(n1, v.reindex(n1.index))] for k, v in dict(mech=mech, inter=inter, gain=gain).items()}, bins={b: {k: summ(v.reindex(n1.index)[w]) for k, v in dict(mech=mech, inter=inter, gain=gain, one=one).items()} for b, w in B.items()})
# not in the protocol, added after no threshold had failed on the embeddings: distance of the threshold from the bound
NUM['gap'] = {}
for name in ('kbs', 'kbs_ind', 'new', 'emb'):
    J, X = load(name)
    if J is not None: g = J[J.method.isin([fx(m) for m in FOUR])]; g = g['t@G'] - g.L; NUM['gap'][name] = dict(min=float(g.min()), below=float((g < .01).mean()), median=float(g.median()))
# ---------------------------------------------------------------- F3: fixed scale against the learned head
for name, base in (('scale_kbs', 'kbs'), ('scale_ind', 'kbs_ind')):
    J, X = load(name)
    if J is None: continue
    J0, X0 = load(base); N = NUM[name] = dict(means=means(X), runs=len(J)); d = lambda c, m: X[c][fs(m)] - X0[c][fx(m)]
    N['H1'] = group([dict(a=m, scale=float(X['A1@G'][fs(m)].mean()), learned=float(X0['A1@G'][fx(m)].mean()), cosine=float(X0['Aq1@G'][fx(m)].mean()), **summ(d('A1@G', m))) for m in FOUR]); N['H2'] = group([dict(a=m, **summ(d('A@G', m), 'G@tG')) for m in FOUR]); N['H3'] = group([dict(a=m, **summ((X['B@G'][fs(m)] - X['A@G'][fs(m)]) - (X0['B@G'][fx(m)] - X0['A@G'][fx(m)]), 'G@tG')) for m in FOUR])
    N['AP'] = group([dict(a=m, **summ(d('AP', m), 'AP1')) for m in FOUR]); N['AUC'] = group([dict(a=m, **summ(d('AUC', m), 'AUC')) for m in FOUR]); N['vsAq'] = group([dict(a=m, **summ(X['A@G'][fs(m)] - X0['Aq@G'][fx(m)], 'G@tG')) for m in FOUR]); N['F1'] = group([dict(a=m, **summ(d('A@F', m), 'F1@tF1')) for m in FOUR]); N['BA'] = group([dict(a=m, **summ(X['B@G'][fs(m)] - X['A@G'][fs(m)], 'G@tG')) for m in FOUR]); N['B'] = group([dict(a=m, **summ(d('B@G', m), 'G@tG')) for m in FOUR])
    me = lambda r, Q, t, l: Q[f'{r}@F'][t(PAIRS[l][0])] - Q[f'{r}@F'][t(PAIRS[l][1])]; N['mech'] = {l: dict(scale=summ(me('A', X, fs, l), 'F1@tF1'), learned=summ(me('A', X0, fx, l), 'F1@tF1'), change=summ(me('A', X0, fx, l) - me('A', X, fs, l), 'F1@tF1')) for l in PAIRS}
    N['near3'] = {m: [float(X['near3'][fs(m)].mean()), float(X0['near3'][fx(m)].mean())] for m in FOUR}
# ---------------------------------------------------------------- F2: size or randomness
f = paths.table('keel', 'size')
if os.path.exists(f):
    S = pd.read_csv(f); N = NUM['f2'] = {}
    for m, g in S.groupby('method'):
        small = g.groupby('dataset').n1tr.min(); small = set(small[small < 10].index); r = N[m] = dict(table={}, small=sorted(small))
        for part, q in (('all', g), ('ten', g[~g.dataset.isin(small)])):
            T = q.groupby(['dataset', 'K', 'model'])[['one', 'allpos', 'G', 'below', 'L', 'b', 'w', 'steps', 'L_in', 'b_in', 'w_in', 't']].mean(); c = lambda v, k, a: T[v].xs((k, a), level=('K', 'model')); r['table'][part] = {f'{k}|{a}': {v: float(h[v].mean()) for v in T.columns} for (k, a), h in T.groupby(level=('K', 'model'))}
            CON = dict(size=((3, 'a'), (3, 'c')), seed=((3, 'b'), (3, 'a')), steps=((3, 'a'), (3, 'e')), validation=((3, 'a'), (10, 'a'))); EXT = dict(val5=((3, 'a'), (5, 'a')), sizeseed=((3, 'b'), (3, 'd')), inner=((3, 'a'), (3, 'M')), sub_seed=((3, 'd'), (3, 'c')), val_seed=((3, 'b'), (10, 'b')))
            for v, mg in (('one', None), ('G', 'G@tG')): r[f'{part}|{v}'] = {k: s for k, s in zip(CON, group([summ(c(v, *a) - c(v, *b), mg) for a, b in CON.values()]))}; r[f'{part}|{v}|ext'] = {k: summ(c(v, *a) - c(v, *b), mg) for k, (a, b) in EXT.items()}
        A = g[g.model.isin(list('abcde'))].copy(); A['dL'], A['dw'], A['db'] = A.L - A.L_in, A.w - A.w_in, A.b - A.b_in; r['shift'] = {f'{k}|{a}': {v: float(h.groupby('dataset')[v].mean().mean()) for v in ('dL', 'dw', 'db')} for (k, a), h in A.groupby(['K', 'model'])}; r['n_fail'] = {f'{k}|{a}': int((h.one > 0).sum()) for (k, a), h in g.groupby(['K', 'model'])}; r['runs'] = int(g.groupby(['dataset', 'fold']).ngroups)
        r['spread'] = {k: float(v) for k, v in dict(L_abs=(A[A.K == 3].assign(v=lambda q: (q.L - q.L_in).abs()).groupby('model').v.mean())).get('L_abs').items()}
write(NUM, 'confirmation_first87' if FIRST else 'confirmation')
