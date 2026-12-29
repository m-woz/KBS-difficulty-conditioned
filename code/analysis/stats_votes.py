"""What the vote of the inner models consists of, on the two benchmarks; contributions to AP on mixtures. Usage: python stats_votes.py      -> results/numbers/votes.json"""
from stats_common import *
D, U, WB, IL, RF = 'iw-BCE(delta)', 'iw-BCE(uniform)', 'wBCE', 'iw-loss(delta)', 'RF (class weights)'; SH, RV, RG = 'iw-BCE(shuffled delta)', 'iw-BCE(reversed delta)', 'iw-BCE(reversed delta, gate)'
fx = lambda m: m + ' [fixed]'; fn = lambda m: m + ' [fixed, no norm]'; nn = lambda m: m + ' [no norm]'; PAIRS = {'class': (U, WB), 'object': (D, IL)}; NUM = {}
MAR = {'G': 'G@tG', 'F': 'F1@tF1'}
for e in ('kbs', 'kbs_ind'):
    N = NUM[e] = {}; J = pd.read_csv(paths.table(paths.GROUP[e], 'votes')); num = [c for c in J.columns if c not in ('dataset', 'method', 'fold', 'seed')]; T = J.groupby(['method', 'dataset'])[num].mean(); X = {c: T[c].unstack('method') for c in num}
    N['means'] = {m: {c: float(v) for c, v in r.items()} for m, r in T.groupby('method').mean().iterrows()}; has = set(J.method)
    N['two_models'] = dict(folds=int(J[J.K == 2].groupby(['dataset', 'fold']).ngroups), datasets=sorted(J[J.K == 2].dataset.unique()))
    # V1: contrasts, Holm over the five main pipelines
    N['V1'] = {}
    for tag, ms in (('usual', [WB, IL, U, D, RF]), ('fixed', [fx(m) for m in (WB, IL, U, D)] + [RF]), ('nonorm', [fn(m) for m in (WB, IL, U, D)])):
        for c in 'GF':
            for a, b in ('CB', 'CS', 'CA', 'BA', 'RA', 'CR', 'BR'): N['V1'][f'{tag}|{c}|{a}-{b}'] = holm([dict(a=m, **summ(X[f'{a}@{c}'][m] - X[f'{b}@{c}'][m], MAR[c])) for m in ms])
    N['V1all'] = {f'{c}|{a}-{b}': holm([dict(a=m, **summ(X[f'{a}@{c}'][m] - X[f'{b}@{c}'][m], MAR[c])) for m in sorted(has) if '[' not in m]) for c in 'GF' for a, b in ('CA', 'CB', 'BA')}
    # V1d: decomposition of the gain
    P = J.set_index(['method', 'dataset', 'fold', 'seed']); dm = lambda s: float(s.groupby('dataset').mean().mean()); N['V1d'] = {}
    for m in sorted(has):
        for c in 'GF':
            A = P.loc[m]; f = A[f'A1@{c}'] > 0
            N['V1d'][f'{m}|{c}'] = {r: dict(total=dm(A[f'{r}@{c}'] - A[f'A@{c}']), fail=dm((A[f'{r}@{c}'] - A[f'A@{c}']).where(f, 0.)), rest=dm((A[f'{r}@{c}'] - A[f'A@{c}']).where(~f, 0.))) for r in 'CB'}
            N['V1d'][f'{m}|{c}']['n_fail'] = int(f.sum())
    # V2: change of the interaction of P12 by the vote
    N['V2'] = {}
    for r in 'CB':
        for l, (a, b) in PAIRS.items():
            g = lambda q: (X[f'{q}@F'][fx(a)] - X[f'{q}@F'][fx(b)]) - (X[f'{q}@F'][fn(a)] - X[f'{q}@F'][fn(b)]); N['V2'][f'{l}|{r}'] = dict(raw=summ(g('A'), 'F1@tF1'), vote=summ(g(r), 'F1@tF1'), change=summ(g('A') - g(r), 'F1@tF1'))
        d = sum((X['A@F'][fx(a)] - X['A@F'][fx(b)]) - (X['A@F'][fn(a)] - X['A@F'][fn(b)]) - (X[f'{r}@F'][fx(a)] - X[f'{r}@F'][fx(b)]) + (X[f'{r}@F'][fn(a)] - X[f'{r}@F'][fn(b)]) for a, b in PAIRS.values()) / 2; N['V2'][f'mean|{r}'] = dict(change=summ(d, 'F1@tF1'))
        for l, (a, b) in PAIRS.items(): N['V2'][f'{l}|{r}']['mech'] = summ((X['A@F'][fx(a)] - X['A@F'][fx(b)]) - (X[f'{r}@F'][fx(a)] - X[f'{r}@F'][fx(b)]), 'F1@tF1'); N['V2'][f'{l}|{r}']['mech_vote'] = summ(X[f'{r}@F'][fx(a)] - X[f'{r}@F'][fx(b)], 'F1@tF1')
    # not in the protocol, added after the results were seen: the same change when three refitted models vote, each with its own transferred threshold (an ensemble that does not keep a threshold with its model)
    for l, (a, b) in PAIRS.items(): N['V2'][f'{l}|R'] = dict(mech=summ((X['A@F'][fx(a)] - X['A@F'][fx(b)]) - (X['R@F'][fx(a)] - X['R@F'][fx(b)]), 'F1@tF1'), mech_vote=summ(X['R@F'][fx(a)] - X['R@F'][fx(b)], 'F1@tF1'))
    # allocations under the vote with a common threshold
    N['order'] = {f'{r}|{b}': summ(X[f'{r}@G'][D] - X[f'{r}@G'][b], 'G@tG') for r in 'ABC' for b in (U, SH, RV)}
    # V3: guarded rule
    hd = [m for m in sorted(has) if X['E@G'][m].notna().any()] if 'E@G' in X else []; N['V3'] = {m: dict(flag=float(X['flag@G'][m].mean()), single={r: float(X[f'{r}1@G'][m].mean()) for r in 'AEC'}, G={r: float(X[f'{r}@G'][m].mean()) for r in 'AEC'}, EA=summ(X['E@G'][m] - X['A@G'][m], 'G@tG'), CE=summ(X['C@G'][m] - X['E@G'][m], 'G@tG')) for m in hd}
    F = J[J.method.isin([fx(m) for m in (WB, IL, U, D)])]; ap, s1 = F['allposA@G'] > 0, F['A1@G'] > 0; N['flags'] = dict(runs=len(F), flagged=int((F['flag@G'] > 0).sum()), allpos=int(ap.sum()), single=int(s1.sum()), flagged_single=int(((F['flag@G'] > 0) & s1).sum()), flagged_not_single=int(((F['flag@G'] > 0) & ~s1).sum()))
    # V6: concentration at the bound
    q = [.1, .25, .5, .75, .9]; N['V6'] = {'all': {k: dict(mean=float(F[k].mean()), q=[float(v) for v in F[k].quantile(q)]) for k in ('near3', 'near2', 'near1', 'gapmed')}}; N['V6'].update({m: {k: float(X[k][m].mean()) for k in ('near3', 'near2', 'near1')} for m in hd})
# V4: tests of the single-class shares with the number of non-zero differences
for e in ('kbs', 'kbs_ind'):
    X2 = pd.read_csv(paths.table(paths.GROUP[e], 'metrics')); X2['s'] = X2['allpos@tG'] + X2['allneg@tG']; Y = X2.groupby(['method', 'dataset']).s.mean().unstack('method'); K11 = pd.read_csv(paths.table(paths.GROUP[e], 'thresholds')); K11['r'], K11['q_'] = K11['allpos@raw'] + K11['allneg@raw'], K11['allpos@q'] + K11['allneg@q']; YR, YQ = (K11.groupby(['method', 'dataset'])[c].mean().unstack('method') for c in ('r', 'q_')); rows = []
    rows += [dict(test='P5', **r) for r in holm([dict(a=m, **summ(Y[nn(m)] - Y[m], alt='less')) for m in (WB, IL, U, D, RV)])]
    for part, ms in (('a', [fx(m) for m in (WB, IL, U, D)]), ('b', [fx(m) for m in (SH, RV, RG)]), ('c', ['LA [heads]', 'Focal [heads]'])): rows += [dict(test='P11', part=part, **r) for r in holm([dict(a=m, **summ(YQ[m] - YR[m], alt='less')) for m in ms if m in YQ.columns and YQ[m].notna().any()])]
    rows += [dict(test='H3', a=b, **r) for b, r in zip((SH, RV), holm([summ(Y[D] - Y[b], alt='less') for b in (SH, RV)]))]
    for t in ('P5', 'P11', 'H3'):
        for part in {r.get('part') for r in rows if r['test'] == t}: holm([r for r in rows if r['test'] == t and r.get('part') == part], 'fam_p')
    NUM[e]['V4'] = rows
# V5: mixtures
P, Q = pd.read_csv(paths.table('mixtures', 'parts.csv')), pd.read_csv(paths.table('mixtures', 'pairs.csv')); k0 = ['d', 'ir', 'mu', 'N', 'rep', 'norm']; pc = [f'part{k}' for k in range(4)]
Q0 = Q[Q.alloc == 'uniform'].set_index(k0 + ['pos', 'neg']).inv; Q['d'+'inv'] = Q.inv - Q.set_index(k0 + ['pos', 'neg']).index.map(Q0).values; Z = NUM['mix'] = dict(parts={}, pairs={}, max_err=float(abs(P[pc].sum(axis=1) - P.d_ap).max()), empty=float(((P.n1_3 + P.n0_3) == 0).mean()))
for (n_, a), g in P.groupby(['norm', 'alloc']): Z['parts'][f'{n_}|{a}'] = dict(d_ap=float(g.d_ap.mean()), parts=[float(v) for v in g[pc].mean()], by_ir={int(i): [float(v) for v in h[pc].mean()] + [float(h.d_ap.mean())] for i, h in g.groupby('ir')})
for (n_, a), g in Q.groupby(['norm', 'alloc']): t = g.groupby(['pos', 'neg'])[['inv', 'dinv']].mean(); Z['pairs'][f'{n_}|{a}'] = dict(inv=t.inv.unstack().values.tolist(), dinv=t.dinv.unstack().values.tolist())
write(NUM, 'votes')
