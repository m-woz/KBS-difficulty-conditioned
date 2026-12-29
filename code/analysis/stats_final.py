"""Main statistics of the article (protocol K14): confirmation on the 83 tasks and on subsets, matched and other seeds, threshold of scikit-learn, practical choice, alarm rule, size of the minority class, objects x steps x seed, fixed scale. Usage: python stats_final.py      -> results/numbers/final.json"""
from stats_common import *
NUM = {}; RF = 'RF (class weights)'
FILES = {'kbs': ('keel', 'rules'), 'kbs_ind': ('independent', 'rules'), 'new83': ('new', 'rules'), 'emb': ('embeddings', 'rules'), 'leaf': ('embeddings', 'rules_leaves'), 'scale83': ('new', 'rules_scale'), 'scale_kbs': ('keel', 'rules_scale'), 'scale_ind': ('independent', 'rules_scale')}


def load(name):
    f = paths.table(*FILES[name]); return unstacked(pd.read_csv(f)) if os.path.exists(f) else (None, None)


sub = lambda X, w: {c: v.loc[w(v.index)] for c, v in X.items()}; four = lambda f, mg=None: group([dict(a=m, **summ(f(m).dropna(), mg)) for m in FOUR]); av = lambda f: sum(f(m) for m in FOUR) / 4
CONSTR = ('nursery', 'balance_scale', 'tic_tac_toe', 'connect_4', 'hayes_roth')


def confirm(X):          # C1-C4 of K13
    N = dict(C1=four(lambda m: X['B@G'][fx(m)] - X['A@G'][fx(m)], 'G@tG'), C4=four(lambda m: X['A1@G'][fx(m)] - X['A1@G'][fn(m)]), RQ3=rq3(X)); N['share'] = {m: dict(norm=float(X['A1@G'][fx(m)].mean()), none=float(X['A1@G'][fn(m)].mean())) for m in FOUR}; return N


def slope(x, Y, extra=None, B=10000):          # Z6: least squares with a bootstrap over tasks
    M = np.column_stack([np.ones(len(x)), x] + (extra or [])); y = np.asarray(Y, float); r = np.random.default_rng(0); est = np.linalg.lstsq(M, y, rcond=None)[0]; bs = []
    for _ in range(B): i = r.integers(len(y), size=len(y)); bs.append(np.linalg.lstsq(M[i], y[i], rcond=None)[0][1])
    return dict(slope=float(est[1]), ci95=[float(q) for q in np.quantile(bs, [.025, .975])], n=len(y))


ALL = {}
for name in ('kbs', 'kbs_ind', 'new83', 'emb', 'leaf'):
    J, X = load(name)
    if J is None: continue
    ALL[name] = (J, X); N = NUM[name] = dict(means=means(X), runs=len(J), datasets=int(J.dataset.nunique())); N.update(confirm(X)); small = name == 'leaf'
    H = J[J.method.isin([fx(m) for m in FOUR])]; s1, fl, ap = H['A1@G'] > 0, H['flag@G'] > 0, H['allposA@G'] > 0
    N['S1'] = dict(runs=len(H), single=int(s1.sum()), allpos=int(ap.sum()), flagged=int(fl.sum()), flagged_single=int((fl & s1).sum()), datasets=int(H[s1].dataset.nunique()), q_single=int((H['Aq1@G'] > 0).sum()), allpos_le=int((ap & (H['t@G'] <= H.L)).sum())); N['S1by'] = {m: dict(runs=len(h), single=int((h['A1@G'] > 0).sum()), flagged=int((h['flag@G'] > 0).sum())) for m in FOUR for h in [H[H.method == fx(m)]]}
    # Z1 crossing
    N['Z1'] = {k: four(lambda m: X[f'XU{c}@G'][t(m)] - X[f'XM{c}@G'][t(m)]) for k, c, t in (('one', '1', fx), ('G', '', fx), ('one_none', '1', fn), ('G_none', '', fn))}; N['Z1']['out'] = four(lambda m: X['XUo@G'][fx(m)] - X['XMo@G'][fx(m)]); N['Z1']['share'] = {t(m): dict(matched=float(X['XM1@G'][t(m)].mean()), unmatched=float(X['XU1@G'][t(m)].mean()), out_m=float(X['XMo@G'][t(m)].mean()), out_u=float(X['XUo@G'][t(m)].mean()), G_m=float(X['XM@G'][t(m)].mean()), G_u=float(X['XU@G'][t(m)].mean())) for m in FOUR for t in (fx, fn)}
    if RF in X['XU1@G']: N['Z1']['rf'] = dict(one=summ(X['XU1@G'][RF] - X['XM1@G'][RF]), G=summ(X['XU@G'][RF] - X['XM@G'][RF]), matched=float(X['XM1@G'][RF].mean()), unmatched=float(X['XU1@G'][RF].mean()))
    # Z2 threshold as in scikit-learn
    N['Z2'] = {r: dict(share={t(m): float(X[f'{r}1@G'][t(m)].mean()) for m in FOUR for t in (fx, fn)}, G=four(lambda m: X[f'{r}@G'][fx(m)] - X['A@G'][fx(m)]), one=four(lambda m: X[f'{r}1@G'][fx(m)] - X['A1@G'][fx(m)]), G_vs_none=four(lambda m: X[f'{r}@G'][fn(m)] - X[f'{r}@G'][fx(m)]), one_none=four(lambda m: X[f'{r}1@G'][fx(m)] - X[f'{r}1@G'][fn(m)]), runs=int((H[f'{r}1@G'] > 0).sum())) for r in ('SG', 'SB')}
    # not in the protocol, added after Z2 had been read: the vote and the pooled rule against the threshold of scikit-learn
    N['Z2x'] = dict(B_SG=four(lambda m: X['B@G'][fx(m)] - X['SG@G'][fx(m)]), C_SG=four(lambda m: X['C@G'][fx(m)] - X['SG@G'][fx(m)]), A_SG_none=four(lambda m: X['A@G'][fn(m)] - X['SG@G'][fn(m)]), dist={r: float((H[c] - H.L).median()) for r, c in dict(pooled='t@G', SG='SGt', SB='SBt').items()}, SGfail=dict(runs=int((H['SG1@G'] > 0).sum()), le=int(((H['SG1@G'] > 0) & (H.SGt <= H.L)).sum()), gt=int(((H['SG1@G'] > 0) & (H.SGt > H.U)).sum())))
    # table of the article: means over the four networks
    N['T1'] = {k: dict(one=100 * float(av(lambda m: X[f'{r}1@G'][t(m)]).mean()), G=float(av(lambda m: X[f'{r}@G'][t(m)]).mean())) for k, r, t in (('A', 'A', fx), ('SG', 'SG', fx), ('Aq', 'Aq', fx), ('Rq', 'Rq', fx), ('R', 'R', fx), ('EB', 'EB', fx), ('E', 'E', fx), ('B', 'B', fx), ('C', 'C', fx), ('I', 'M', fx), ('nA', 'A', fn), ('nSG', 'SG', fn), ('nB', 'B', fn), ('nC', 'C', fn))}; N['T1q'] = {k: {c: float(av(lambda m: X[c][t(m)]).mean()) for c in ('AUC', 'AP')} for k, t in (('norm', fx), ('none', fn))}
    # Z3 practical choice, Z4 parts, Z5 alarm
    N['Z3'] = dict(Bnorm_Anone=four(lambda m: X['B@G'][fx(m)] - X['A@G'][fn(m)], 'G@tG'), Cnorm_Anone=four(lambda m: X['C@G'][fx(m)] - X['A@G'][fn(m)], 'G@tG'), Anone_Anorm=four(lambda m: X['A@G'][fn(m)] - X['A@G'][fx(m)], 'G@tG'), BA_none=four(lambda m: X['B@G'][fn(m)] - X['A@G'][fn(m)], 'G@tG'), BA_inter=four(lambda m: X['B@G'][fx(m)] - X['A@G'][fx(m)] - X['B@G'][fn(m)] + X['A@G'][fn(m)]), Bnorm_Bnone=four(lambda m: X['B@G'][fx(m)] - X['B@G'][fn(m)], 'G@tG'), AP=four(lambda m: X['AP'][fn(m)] - X['AP'][fx(m)], 'AP'), AUC=four(lambda m: X['AUC'][fn(m)] - X['AUC'][fx(m)], 'AUC'), F1=four(lambda m: X['A@F'][fn(m)] - X['A@F'][fx(m)], 'F1@tF1'), F1_B=four(lambda m: X['B@F'][fx(m)] - X['A@F'][fn(m)], 'F1@tF1'))
    N['Z4'] = {k: four(lambda m: X[f'{a}@G'][t(m)] - X[f'{b}@G'][t(m)], 'G@tG') for k, a, b, t in (('I-A', 'M', 'A', fx), ('B-I', 'B', 'M', fx), ('C-B', 'C', 'B', fx), ('C-A', 'C', 'A', fx), ('I-A none', 'M', 'A', fn), ('B-I none', 'B', 'M', fn))}
    N['Z5'] = {m: {k: float(X[c][fx(m)].mean()) for k, c in dict(flag='flag@G', A1='A1@G', E1='E1@G', EB1='EB1@G', A='A@G', E='E@G', EB='EB@G', B='B@G', C='C@G').items()} for m in FOUR}; N['Z5t'] = dict(E_A=four(lambda m: X['E@G'][fx(m)] - X['A@G'][fx(m)]), EB_A=four(lambda m: X['EB@G'][fx(m)] - X['A@G'][fx(m)]), B_EB=four(lambda m: X['B@G'][fx(m)] - X['EB@G'][fx(m)]), C_E=four(lambda m: X['C@G'][fx(m)] - X['E@G'][fx(m)]))
    N['Rq'] = {k: four(lambda m: X[f'{a}@G'][fx(m)] - X[f'{b}@G'][fx(m)], 'G@tG') for k, a, b in (('Aq-A', 'Aq', 'A'), ('Rq-A', 'Rq', 'A'), ('R-A', 'R', 'A'), ('B-Rq', 'B', 'Rq'))}
    N['S4'] = {t: {c: {k: summ(X[c][tg(a)] - X[c][tg(b)], {'AP': 'AP', 'AUC': 'AUC'}.get(c)) for k, (a, b) in dict(copies=(D, U), loss=(IL, WB)).items()} for c in ('AP', 'AUC', 'TPR', 'FPR')} for t, tg in (('norm', fx), ('none', fn))}
    N['gap'] = dict(min=float((H['t@G'] - H.L).min()), median=float((H['t@G'] - H.L).median()), below=float((H['t@G'] - H.L < .01).mean()))
if 'new83' in ALL:
    J, X = ALL['new83']; NUM['new75'] = confirm(sub(X, lambda i: i.str.startswith('new:'))); NUM['new78'] = confirm(sub(X, lambda i: ~i.str.split(':').str[1].isin(CONSTR))); NUM['new75']['n'], NUM['new78']['n'] = int((X['AP'].index.str.startswith('new:')).sum()), int((~X['AP'].index.str.split(':').str[1].isin(CONSTR)).sum())
# Z6 advantage of copies and the size of the minority class; Z7 zero differences
Z6, pool = {}, []
for name in ('kbs', 'kbs_ind', 'new83'):
    if name not in ALL: continue
    J, X = ALL[name]; n1, n = J.groupby('dataset').n1tr.mean(), J.groupby('dataset').ntr.mean(); d = sum(X['A@F'][fx(a)] - X['A@F'][fx(b)] for a, b in PAIRS.values()) / 2; x, ir = np.log(n1.reindex(d.index)).values, np.log(((n - n1) / n1).reindex(d.index)).values; Z6[name] = dict(alone=slope(x, d), with_ir=slope(x, d, [ir])); pool.append(pd.DataFrame(dict(x=x, ir=ir, d=d.values, c=name)))
    w = n1.reindex(d.index) < 50; Z6[name]['below50'] = summ(d[w.values]); Z6[name]['above50'] = summ(d[~w.values]) if (~w).sum() > 2 else None
    NUM[name]['Z7'] = {l: summ(X['A@F'][fx(a)] - X['A@F'][fx(b)], 'F1@tF1') for l, (a, b) in PAIRS.items()}
if pool: Q = pd.concat(pool); co = [(Q.c == c).astype(float).values for c in Q.c.unique()[1:]]; Z6['pooled'] = dict(alone=slope(Q.x.values, Q.d.values, co), with_ir=slope(Q.x.values, Q.d.values, co + [Q.ir.values]))
NUM['Z6'] = Z6
# W: objects, steps, seed
f = paths.table('keel', 'factorial')
if os.path.exists(f) and len(W := pd.read_csv(f)) > 70000:
    W['matched'] = W.tseed == W.mseed; back = {'wBCE_fixed_': WB, 'iw-loss_delta_fixed_': IL, 'iw-BCE_uniform_fixed_': U, 'iw-BCE_delta_fixed_': D}; NW = NUM['W'] = dict(rows=len(W), methods=sorted(W.method.unique()), equal_steps=int((W.groupby('dataset').steps_in.max() == W.groupby('dataset').steps_full.max()).sum())); assert set(W.method) == set(back), set(W.method); W['method'] = W.method.map(back)
    def cells(Q, v): return Q.groupby(['dataset', 'method', 'cell'])[v].mean().unstack('cell')
    for tag, seeds in (('conf', (1, 2)), ('all', (0, 1, 2)), ('seed0', (0,))):
        M = W[W.matched & W.mseed.isin(seeds)]; NW[tag] = {}
        for v in ('one', 'out', 'G', 'L'):
            C = cells(M, v); g = lambda a, b: four(lambda m: (C[a] - C[b]).xs(m, level='method')); NW[tag][v] = dict(objects=g('ai', 'si'), objects_full=g('af', 'sf'), steps=g('af', 'ai'), steps_sub=g('sf', 'si'), both=g('af', 'si'), means={m: {c: float(C[c].xs(m, level='method').mean()) for c in C} for m in FOUR})
    NW['seed'] = {}
    for v in ('one', 'out', 'G'):
        C = W.groupby(['dataset', 'method', 'matched'])[v].mean().unstack('matched'); NW['seed'][v] = four(lambda m: (C[False] - C[True]).xs(m, level='method')); A = W[W.cell == 'af'].groupby(['dataset', 'method', 'matched'])[v].mean().unstack('matched'); NW['seed'][v + '_af'] = four(lambda m: (A[False] - A[True]).xs(m, level='method')); NW['seed'][v + '_cells'] = {m: {c: {str(k): float(q) for k, q in h.groupby('matched')[v].mean().items()} for c, h in W[W.method == m].groupby('cell')} for m in FOUR}
    big = W.groupby('dataset').ntr.max(); big = set(big[big > 384].index); C = cells(W[W.matched & W.dataset.isin(big)], 'one'); NW['big'] = dict(n=len(big), objects=four(lambda m: (C['ai'] - C['si']).xs(m, level='method')), steps=four(lambda m: (C['af'] - C['ai']).xs(m, level='method')))
    C = cells(W[W.matched], 'L'); C1 = W[W.matched].assign(up=lambda q: q.L).groupby(['dataset', 'method', 'cell']).L.mean().unstack('cell'); NW['L_means'] = {m: {c: float(C1[c].xs(m, level='method').mean()) for c in C1} for m in FOUR}
# S: fixed scale on the new tasks, and the same comparison on the two benchmarks
for name, base in (('scale83', 'new83'), ('scale_kbs', 'kbs'), ('scale_ind', 'kbs_ind')):
    J, X = load(name)
    if J is None or base not in ALL: continue
    X0 = ALL[base][1]; d = lambda c, m, t=fx, c0=None: X[c][fs(m)] - X0[c0 or c][t(m)]; N = NUM[name] = dict(means=means(X), runs=len(J), datasets=int(J.dataset.nunique()))
    N['S1'] = four(lambda m: d('A1@G', m)); N['S1share'] = {m: dict(scale=float(X['A1@G'][fs(m)].mean()), learned=float(X0['A1@G'][fx(m)].mean()), none=float(X0['A1@G'][fn(m)].mean()), sk=float(X['SG1@G'][fs(m)].mean())) for m in FOUR}; N['S2'] = four(lambda m: d('A@G', m), 'G@tG'); N['S3'] = four(lambda m: d('AP', m), 'AP1'); N['AUC'] = four(lambda m: d('AUC', m), 'AUC'); N['F1'] = four(lambda m: d('A@F', m), 'F1@tF1')
    for m, r in zip(FOUR, N['S3']): r['noninf'] = r['ci90'][0] > -.01
    N['T1'] = {k: dict(one=100 * float(av(lambda m: X[f'{r}1@G'][fs(m)]).mean()), G=float(av(lambda m: X[f'{r}@G'][fs(m)]).mean())) for k, r in (('A', 'A'), ('SG', 'SG'), ('B', 'B'), ('C', 'C'))}; N['T1q'] = {c: float(av(lambda m: X[c][fs(m)]).mean()) for c in ('AUC', 'AP')}; N['none'] = dict(G=four(lambda m: d('A@G', m, fn), 'G@tG'), AP=four(lambda m: d('AP', m, fn), 'AP1'), AUC=four(lambda m: d('AUC', m, fn), 'AUC'), F1=four(lambda m: d('A@F', m, fn), 'F1@tF1')); N['vsB'] = four(lambda m: X['A@G'][fs(m)] - X0['B@G'][fx(m)], 'G@tG'); N['BA'] = four(lambda m: X['B@G'][fs(m)] - X['A@G'][fs(m)], 'G@tG'); N['S'] = dict(S1=all(r['d'] < 0 and r['p_holm'] < .05 for r in N['S1']), S2=all(r['d'] > 0 and r['p_holm'] < .05 for r in N['S2']), S3=all(r['noninf'] for r in N['S3']))
write(NUM, 'final')
