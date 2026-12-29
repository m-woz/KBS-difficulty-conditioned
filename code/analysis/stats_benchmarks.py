"""Comparisons on the two benchmarks: all 26 (14) pipelines, 2 x 2 design, order of the weights, equivalence, wins, families. Usage: python stats_benchmarks.py      results/per_run/{keel,independent}/metrics.csv.gz -> results/numbers/benchmarks.json"""
from stats_common import *
D2, U, SH, RV, KN, WB, IL = 'iw-BCE(delta)', 'iw-BCE(uniform)', 'iw-BCE(shuffled delta)', 'iw-BCE(reversed delta)', 'iw-BCE(kNN)', 'wBCE', 'iw-loss(delta)'
FAMS = {'design': [(D2, U), (IL, WB), (U, WB), (D2, IL)], 'ordering': [(D2, SH), (D2, RV), (SH, RV), (D2, KN)], 'generators': [('Gauss(delta)', D2), ('MVGen-adv', D2)],
        'baselines': [(D2, b) for b in ['plain', 'SMOTE->net', 'RB-CCR->net', 'Focal', 'LA', 'LDAM-DRW', 'CB', 'RF (class weights)', 'SMOTE->RF', 'iw-RF(delta)', 'LightGBM (class weights)', 'RB-CCR->SVM']]}
fx = lambda m: m + ' [fixed]'; nn = lambda m: m + ' [no norm]'
FAMS['design_fixed'] = [(fx(a), fx(b)) for a, b in FAMS['design']]; FAMS['design_nonorm'] = [(nn(a), nn(b)) for a, b in FAMS['design']] + [(nn(D2), nn(RV))]
GROUPS = {'A': ['AUC', 'AP', 'G@05', 'F1@05'], 'B': ['G@tG', 'F1@tF1'], 'C': ['F1@tG']}      # threshold 0.5 / criterion-specific thresholds / F1 under the G-mean threshold
NUM = {}
for exp in ('kbs', 'kbs_ind'):
    J = pd.read_csv(paths.table(paths.GROUP[exp], 'metrics')); J['single@tG'] = J['allpos@tG'] + J['allneg@tG']; J['single@05'] = J['allpos@05'] + J['allneg@05']
    num = [c for c in J.columns if c not in ('dataset', 'method', 'fold', 'seed')]
    T = J.groupby(['method', 'dataset'])[num].mean(); M = T.groupby('method').mean(); X = {c: T[c].unstack('method') for c in num}
    N = NUM[exp] = dict(n_jobs=len(J), n_datasets=J.dataset.nunique(), methods=sorted(J.method.unique()), means={m: {c: float(v) for c, v in r.items()} for m, r in M.iterrows()})
    N['families'] = {f: sorted(d for d in J.dataset.unique() if family(d) == f) for f in sorted({family(d) for d in J.dataset.unique()})}
    has = lambda *m: all(x in M.index for x in m)
    N['comp'] = {}
    small = J.groupby('dataset').n1tr.min(); small = sorted(small[small <= 7].index); N['small'] = small
    for f, pairs in FAMS.items():
        pairs = [p for p in pairs if has(*p)]
        if not pairs: continue
        for g, mets in GROUPS.items():
            N['comp'][f'{f}|{g}'] = holm([dict(a=a, b=b, m=m, **summ((X[m][a] - X[m][b]), m)) for a, b in pairs for m in mets])
            N['comp'][f'{f}|{g}|nosmall'] = holm([dict(a=a, b=b, m=m, **summ((X[m][a] - X[m][b]).drop(small), m)) for a, b in pairs for m in mets])
    # 2x2: interaction (difference of the copy effect between allocations) and main effects
    N['interaction'] = {}
    for tag, q in [('', lambda m: m), ('fixed', fx), ('nonorm', nn)]:
        if not has(q(D2), q(IL), q(U), q(WB)): continue
        for m in ['AUC', 'AP', 'G@05', 'G@tG', 'F1@tG', 'F1@tF1']:
            x = X[m]; a, b, c, d = x[q(D2)], x[q(IL)], x[q(U)], x[q(WB)]
            N['interaction'][f'{tag}|{m}'] = dict(inter=summ((a - b) - (c - d), m), mech=summ(((a - b) + (c - d)) / 2, m), alloc=summ(((a - c) + (b - d)) / 2, m))
    # F-beta with criterion-specific thresholds and expected cost (all pipelines ranked together)
    CR = ['F1@tF1', 'F05@tF05', 'F2@tF2']; ref = ['RF (class weights)', 'SMOTE->RF', 'LightGBM (class weights)', 'SVM', U, WB]
    N['fbeta'] = holm([dict(a=D2, b=b, m=m, **summ(X[m][D2] - X[m][b])) for b in ref if has(b) for m in CR])
    N['fbeta_best_net'] = holm([dict(a=a, b='RF (class weights)', m=m, **summ(X[m][a] - X[m]['RF (class weights)'])) for a in (U, RV, D2) for m in CR])
    base = [m for m in M.index if '[' not in m]; N['rank_methods'] = base
    N['cost'] = {}
    for c in [1, 2, 5, 10, 20, 50]:
        x = X[f'NEC{c}'][base]; rk = x.rank(axis=1).mean(); N['cost'][c] = dict(mean=x.mean().to_dict(), rank=rk.to_dict(), ranksum=float(rk.sum()), test=summ(x[D2] - x['RF (class weights)']))
    N['ranks'] = {m: X[m][base].rank(axis=1, ascending=False).mean().to_dict() for m in ['AUC', 'AP', 'G@05', 'F1@05', 'G@tG', 'F1@tF1']}
    # single-class folds: decomposition of differences and gains, fold by fold
    P = J.set_index(['method', 'dataset', 'fold', 'seed']); dm = lambda s: s.groupby('dataset').mean().mean()
    N['decomp'] = {}
    for a, b in [(D2, SH), (D2, RV), (D2, U), (U, WB), (D2, IL)]:
        A, B = P.loc[a], P.loc[b]; fa, fb = A['single@tG'] > 0, B['single@tG'] > 0; d = A['G@tG'] - B['G@tG']; both = ~fa & ~fb
        N['decomp'][f'{a}|{b}'] = dict(total=dm(d), failure=dm(d.where(fa | fb, 0.0)), rest=dm(d.where(both, 0.0)), common_mean_a=float(A['G@tG'][both].mean()), common_mean_b=float(B['G@tG'][both].mean()), share_common=float(both.mean()),
                                       common_test=summ((A['G@tG'] - B['G@tG'])[both].groupby('dataset').mean()))
    N['gain'] = {}
    for m in M.index:
        A = P.loc[m]; f = A['single@tG'] > 0
        N['gain'][m] = {f'{k}|{w}': dm((A[f'G@{k}'] - A['G@tG']).where(f if w == 'fail' else ~f, 0.0)) for k in ('rate', 'oracle', 'own') for w in ('fail', 'rest')}
        N['gain'][m].update(allpos=float(A['allpos@tG'].mean()), allneg=float(A['allneg@tG'].mean()), n_fail=int(f.sum()), n_fail_folds=int(f.groupby(['dataset', 'fold']).any().sum()), n_fail_ds=int(f.groupby('dataset').any().sum()),
                            G_nofail=float(A['G@tG'][~f].mean()))
    nets = [m for m in M.index if '[' not in m and not any(t in m for t in ('RF', 'SVM', 'LightGBM'))]
    N['own'] = holm([dict(a=m, b='refit', m='single', **summ(X['single@own'][m] - X['single@tG'][m], alt='less')) for m in nets])
    N['own_G'] = holm([dict(a=m, b='refit', m='G', **summ(X['G@own'][m] - X['G@tG'][m], 'G@tG')) for m in base])
    N['rate_order'] = [dict(a=D2, b=b, **summ(X['G@rate'][D2] - X['G@rate'][b], 'G@rate')) for b in (SH, RV, U, 'RF (class weights)', 'SMOTE->RF', 'LightGBM (class weights)') if has(b)]
    N['own_order'] = [dict(a=D2, b=b, **summ(X['G@own'][D2] - X['G@own'][b], 'G@own')) for b in (SH, RV, U, 'RF (class weights)', 'SMOTE->RF', 'LightGBM (class weights)') if has(b)]
    bins = pd.cut(J.n1tr, [0, 10, 20, 40, 80, 10 ** 6], right=False); N['single_by_n1'] = {m: [float(v) for v in g] for m, g in J.groupby(['method', bins], observed=False)['single@tG'].mean().unstack().iterrows()}
    # seed noise
    sd = J.groupby(['method', 'dataset', 'seed'])[['AUC', 'AP', 'G@05', 'F1@05', 'F1@tF1']].mean().groupby(['method', 'dataset']).std(ddof=1).groupby('method').mean(); N['seed_sd'] = {m: r.to_dict() for m, r in sd.iterrows()}
    # H1-H4 of the protocol for the independent tasks (also computed for KEEL, where they are descriptive)
    H = {}
    H['H1'] = summ(X['AUC'][D2] - X['AUC'][SH], 'AUC')
    H['H2p'], H['H2r'] = summ(X['prec@05'][D2] - X['prec@05'][RV], alt='less'), summ(X['rec@05'][D2] - X['rec@05'][RV], alt='greater'); holm([H['H2p'], H['H2r']])
    H['H2f'] = summ(X['fpr@05'][D2] - X['fpr@05'][RV], alt='greater')
    H['H3s'], H['H3r'] = summ(X['single@tG'][D2] - X['single@tG'][SH], alt='less'), summ(X['single@tG'][D2] - X['single@tG'][RV], alt='less'); holm([H['H3s'], H['H3r']])
    for k, b in (('H3s', SH), ('H3r', RV)):
        v = (X['single@tG'][D2] - X['single@tG'][b]).values; v = v[abs(v) > 1e-12]
        if 0 < len(v) <= 16:                                            # exact signed-rank test on the non-zero differences (all sign patterns)
            rk = stats.rankdata(abs(v)); obs = rk[v > 0].sum(); S = ((np.arange(2 ** len(v))[:, None] >> np.arange(len(v))) & 1) @ rk; H[k]['p_exact'] = float((S <= obs + 1e-9).mean())
        H[k]['nonzero'] = len(v)
    H['H4'] = summ(X['G@tG'][D2] - X['G@tG'][SH], 'G@tG', alt='greater'); N['H'] = H
    # K9: normalisation off vs on; variance ratio
    if has(nn(D2)):
        N['norm_single'] = holm([dict(a=nn(m), b=m, m='single', **summ(X['single@tG'][nn(m)] - X['single@tG'][m], alt='less')) for m in (WB, IL, U, D2, RV)])
        N['norm_G'] = holm([dict(a=nn(m), b=m, m=k, **summ(X[k][nn(m)] - X[k][m], k)) for m in (WB, IL, U, D2, RV) for k in ('AUC', 'AP', 'G@tG', 'F1@tF1')])
        N['norm_H7'] = summ(X['AUC'][nn(D2)] - X['AUC'][nn(RV)], 'AUC')
        N['norm_P8'] = holm([dict(a=nn(D2), b=b, **summ(X['AP'][nn(D2)] - X['AP'][b], 'AP', alt='less')) for b in (nn(RV), nn(U))])
        N['fixed_P3'] = holm([dict(a=a, b=b, **summ(X['F1@tF1'][a] - X['F1@tF1'][b], 'F1@tF1', alt='greater')) for a, b in ((fx(U), fx(WB)), (fx(D2), fx(IL)))])
        N['fixed_vs_usual'] = [dict(a=fx(m), b=m, m=k, **summ(X[k][fx(m)] - X[k][m], k)) for m in (WB, IL, U, D2) for k in ('AUC', 'AP', 'G@05', 'F1@tF1')]
        g = J.drop_duplicates(['dataset', 'fold']).groupby('dataset')[['ntr', 'n1tr']].mean(); b = np.minimum(128, g.ntr); r = (g.ntr - g.n1tr) / g.n1tr; phi = (g.ntr - b) / (g.ntr - 1)
        R = phi * r ** 2 / (phi + 4 * (r - 1)); N['P4'] = {}
        for tag, (a, bb) in {'class': (fx(U), fx(WB)), 'object': (fx(D2), fx(IL))}.items():
            for k in ('F1@tF1', 'AP', 'AUC'):
                d = (X[k][a] - X[k][bb]).reindex(R.index); s = stats.spearmanr(R, d, alternative='greater'); hi = R > 1
                N['P4'][f'{tag}|{k}'] = dict(rho=float(s.statistic), p=float(s.pvalue), n_hi=int(hi.sum()), d_hi=float(d[hi].mean()), d_lo=float(d[~hi].mean()) if (~hi).any() else None)
        JJ = J[J.bound_lo.notna() & J.method.str.contains('fixed')]
        N['bounds'] = dict(gap_min_to_bound=float((JJ.tmin - JJ.bound_lo).abs().median()), share_at_bound=float(((JJ.tmin - JJ.bound_lo) < 1e-3).mean()), bound_final=float(JJ.bound_lo.median()), bound_inner=float(JJ.bound_lo_in.median()),
                           t_minus_L=float((JJ.tG - JJ.bound_lo).median()), shift_sd=float((JJ.bound_lo - JJ.bound_lo_in).std()), share_t_below_L=float((JJ.tG <= JJ.bound_lo).mean()), share_allpos=float(JJ['allpos@tG'].mean()),
                           allpos_with_t_below_L=float(((JJ.tG <= JJ.bound_lo) & (JJ['allpos@tG'] > 0)).sum() / max((JJ['allpos@tG'] > 0).sum(), 1)))
write(NUM, 'benchmarks')
